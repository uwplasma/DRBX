"""Private, transactional metric checkpoints for each source plane."""

from contextlib import closing
from hashlib import sha256
from itertools import groupby, islice
import json
from pathlib import Path
import sqlite3

import numpy as np

from .storage import arrays, connect_ro


METRIC_PACK_LEAVES = 16
_VERSION = 1
_SCHEMA = '''
    CREATE TABLE packs (
        name TEXT PRIMARY KEY,
        identity TEXT NOT NULL,
        manifest TEXT NOT NULL,
        payload BLOB NOT NULL,
        digest TEXT NOT NULL
    )
'''


def metric_pack_jobs(clips):
    """Group ordered clip descriptors into fixed-size jobs within each plane."""
    by_plane = groupby(clips, key=lambda task: (task['plane'], task['observation']))
    for (plane, observation), descriptors in by_plane:
        while block := list(islice(descriptors, METRIC_PACK_LEAVES)):
            base = Path(block[0]['output']).parent.parent
            bounds = [list(task['bounds']) for task in block]
            yield dict(kind='metric_pack', output=base/'metric'/f'pack_{bounds[0][0]:09d}',
                       plane=plane, observation=observation, bounds=bounds)


def metric_checkpoint(target):
    """The pack path is a logical job name within its plane's checkpoint."""
    return target.parent.with_suffix('.sqlite')


def _version(db, checkpoint):
    version, = db.execute('PRAGMA user_version').fetchone()
    if version not in (0, _VERSION):
        raise RuntimeError(f'Unknown metric checkpoint format: {checkpoint}')
    return version


def _digest(manifest, payload):
    checksum = sha256(manifest.encode())
    checksum.update(payload)
    return checksum.hexdigest()


def write_metric_pack(target, identity, leaves):
    """Compute a bounded pack before taking the write lock for its transaction."""
    index = {}
    payload = bytearray()
    for (lo, _), values in leaves:
        specs = {}
        for name, value in values.items():
            array = np.asarray(value)
            if array.dtype.hasobject or array.dtype.fields is not None:
                raise TypeError('Metric packs require plain numeric arrays')
            payload.extend(bytes(-len(payload) % 64))
            specs[name] = dict(offset=len(payload), shape=array.shape, dtype=array.dtype.str)
            if array.nbytes:
                payload.extend(memoryview(np.ascontiguousarray(array)).cast('B'))
        index[f'leaf_{lo:09d}'] = specs
    manifest = json.dumps(index, separators=(',', ':'))
    checksum = _digest(manifest, payload)
    checkpoint = metric_checkpoint(target)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(checkpoint, timeout=60)) as db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('BEGIN IMMEDIATE')
        if not _version(db, checkpoint):
            db.execute(_SCHEMA)
            db.execute(f'PRAGMA user_version={_VERSION}')
        db.execute('INSERT INTO packs VALUES (?, ?, ?, ?, ?)',
                   (target.name, identity, manifest, payload, checksum))
        db.commit()


def completed_metric_records(root, tasks):
    """Validate each requested committed pack, opening a plane only once."""
    def checkpoint_for(task):
        return metric_checkpoint(root/task['output'])

    records = {}
    for checkpoint, group in groupby(tasks, key=checkpoint_for):
        if not checkpoint.exists():
            continue
        # Open read-write so SQLite can recover a journal from a stopped worker.
        with closing(sqlite3.connect(checkpoint, timeout=60)) as db:
            if not _version(db, checkpoint):
                continue
            for task in group:
                name = Path(task['output']).name
                row = db.execute('SELECT identity, manifest, payload, digest FROM packs WHERE name=?',
                                 (name,)).fetchone()
                if row is None:
                    continue
                identity, manifest, payload, checksum = row
                if identity != task['identity']:
                    raise RuntimeError(f'Resume task identity changed: {checkpoint}/{name}')
                if _digest(manifest, payload) != checksum:
                    raise RuntimeError(f'Resume task product changed: {checkpoint}/{name}')
                records[task['output']] = dict(identity=identity, new_rays=0, digest=checksum)
    return records


def metric_leaves(source, keys=None):
    """Iterate logical metric leaves by their original names and order."""
    source = Path(source)
    checkpoint = source/'metric.sqlite'
    legacy = sorted((source/'metric').glob('leaf_*'))
    if checkpoint.exists() and legacy:
        raise RuntimeError(f'Mixed metric storage in {source}')
    if not checkpoint.exists():
        for path in legacy:
            yield path.name, arrays(path, keys)
        return
    with closing(connect_ro(checkpoint)) as db:
        if not _version(db, checkpoint):
            raise RuntimeError(f'Uninitialized metric checkpoint: {checkpoint}')
        for manifest, payload in db.execute('SELECT manifest, payload FROM packs ORDER BY name'):
            for leaf, specs in json.loads(manifest).items():
                values = {}
                for key in specs if keys is None else keys:
                    spec = specs[key]
                    values[key] = np.ndarray(spec['shape'], spec['dtype'],
                                             buffer=payload, offset=spec['offset'])
                yield leaf, values
