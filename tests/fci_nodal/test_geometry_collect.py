"""Exercise geometry collection with committed owner, source and fit products."""

from concurrent.futures import Future
from contextlib import closing
import sqlite3
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from drbx.fci_nodal._hashing import sha256_file
from drbx.fci_nodal.case._adoption import identify_adopted, validate_adoption
from drbx.fci_nodal.geometry_build import _shard_schedule, sharded
from drbx.fci_nodal.geometry_build._metric_packs import write_metric_pack
from drbx.fci_nodal.geometry_build._shard_schedule import Scheduler, commit
from drbx.fci_nodal.geometry_build.indexed_output import Writer
from drbx.fci_nodal.geometry_build.parallel_geometry_reader import frame_info
from drbx.fci_nodal.geometry_build.reader import GEOMETRY_SCHEMAS, GeometryReader
from drbx.fci_nodal.geometry_build.storage import FrameWriter, arrays, dump, load
from drbx.fci_nodal.operator_build.parallel.indexed_input import IndexedInput


def collect_case(attempt):
    output = attempt / 'indexed'
    root = attempt / 'indexed.shard-work'
    for name in ('attempts', 'plans'):
        (root / name).mkdir(parents=True)
    identity = 'geometry-build'
    m = dict(N=2, replication_periods=1, field_periods=1, symmetry='none',
             fingerprint='configuration', filter_spec=SimpleNamespace(as_dict=lambda: {}))
    plan = dict(N=2, E=2, NN=4, K=2, p=1, plane_nodes=2, storage_bins=2,
                polygon_prefix=1, coverage=[], ad_per_period=[2, 2], physical_wall_rows=1)
    dump(root / 'assembly_plan.json', plan)
    dump(root / 'build.json', dict(identity=identity))
    parts = [
        dict(kind='plane', output='parts/plane000', plane=0),
        dict(kind='polygon', output='parts/polygon_000000000000', bounds=[0, 1]),
        dict(kind='physical_wall', output='parts/wall_000000000000', bounds=[0, 1]),
        dict(kind='physical_wall', output='parts/wall_000000000001', bounds=[1, 1]),
    ]

    def owner(task, private, target):
        with closing(Writer(private, m, plan, owner_part=True)) as writer:
            writer.part_start(target.name)
            rows = {'plane': [(0, 1, 'z'), (1, 2, 'a')], 'polygon': [(2, 3, 'p')]}
            for lo, hi, label in rows.get(task['kind'], []):
                writer.emit(label, dict(faces=np.array([[lo, hi]]),
                                        face_splice_provenance=np.array([task['kind'] == 'plane'], np.uint8)),
                            [lo], [lo // 2])
            if task['kind'] == 'physical_wall' and task['bounds'][0] == 0:
                writer.emit('wall', dict(wall=np.array([[0, 0.5]])), [0], [0])
            writer.db.commit()
            writer.q.commit()
            products = ['index.sqlite', 'parallel_geometry_spans.sqlite']
            if writer.spec:
                products.append('geometry.gds')
            return writer.spec, products, 0

    def fit(task, private, _target):
        keys = np.asarray(task['keys'])
        FrameWriter(private).write('.', dict(keys=keys, ncol=np.ones_like(keys)), dict(stage='fits'))
        return {}, ['complete.json', 'geometry.gds'], 0

    with closing(Scheduler(root, SimpleNamespace(workers=1), m, identity)) as scheduler:
        for job in scheduler.tasks('owners', parts):
            commit(root, job, owner)
        for job in scheduler.tasks('fits', [
            dict(kind='fit', output='fit_tasks/leaf_000000000', keys=list(range(4))),
        ]):
            commit(root, job, fit)
    for name, rays in [('source/p000/clip/leaf_000000000', 3),
                       ('source/p001/observation', 7), ('census/p000', 99)]:
        dump(root / name / 'job_complete.json', dict(new_rays=rays))
    return root, output, m, plan, parts, identity


def collect_finished(case):
    root, output, m, plan, parts, identity = case
    with closing(Scheduler(root, SimpleNamespace(workers=1), m, identity)) as scheduler:
        with patch.object(scheduler.pools[0], 'submit', side_effect=AssertionError('Fit was dispatched')):
            sharded.collect(root, output, scheduler, m, plan, parts, identity, 10)


def file_hashes(root):
    return {path.relative_to(root): sha256_file(path) for path in root.rglob('*') if path.is_file()}


def test_collect_publishes_canonical_products(tmp_path):
    case = collect_case(tmp_path)
    root, output, *_ = case
    collect_finished(case)
    complete = load(output / 'sharded_geometry_complete.json')
    assert complete['new_rays'] == 10
    assert complete['products'] == {name: sha256_file(output / name) for name in complete['products']}
    sharded.verify_publication(output, complete['identity'])
    assert load(root / 'plans/fits.done') == {'tasks': 1, 'reused': 1}
    assert not (output / 'source').exists()
    marker = root / 'source/p000/clip/leaf_000000000/job_complete.json'
    assert load(marker)['new_rays'] == 3
    assert marker.stat().st_nlink == 1
    census = 'census/p000/job_complete.json'
    assert (root / census).samefile(output / census)
    gds = 'builders/plane000/geometry.gds'
    assert (root / 'parts/plane000' / gds.split('/')[-1]).samefile(output / gds)
    assert not (output / 'builders/wall_000000000001').exists()
    assert not list((output / 'builders').glob('*/owners'))
    assert not list((root / 'parts').glob('*/builders'))
    with closing(GeometryReader(output)) as reader:
        np.testing.assert_array_equal(reader.read('faces', 0, 3), [[0, 1], [1, 2], [2, 3]])
        rows = list(reader.db.execute("select path,sequence from chunks where name='faces' order by sequence"))
        assert [(path.rsplit('/', 1)[-1], sequence) for path, sequence in rows] == [
            ('z', 0), ('a', 1), ('p', 2),
        ]
    with closing(IndexedInput(output)) as q:
        q.identity()
        np.testing.assert_array_equal(q.take('faces', [2, 0, 2]), [[2, 3], [0, 1], [2, 3]])
        np.testing.assert_array_equal(q.read('wall', 0, 1), [[0, 0.5]])
    adoption = identify_adopted({'indexed_geometry': output})
    assert [name for name in adoption['files'] if '/builders/' in name] == [
        str(path) for path in sorted((output / 'builders').glob('*/geometry.gds'))
    ]
    validate_adoption('geometry', adoption, (2, 2, 'none', 1), {}, SimpleNamespace(field_filter=None))
    np.testing.assert_array_equal(arrays(output / 'fits/leaf_000000000')['keys'], np.arange(4))
    before = file_hashes(output)
    output.rename(tmp_path / 'first')
    collect_finished(case)
    assert file_hashes(output) == before


@pytest.mark.parametrize('relative, error', [
    ('parts/plane000/index.sqlite', 'Owner part changed'),
    ('parts/plane000/geometry.gds', 'Owner part changed'),
    ('parts/plane000/parallel_geometry_spans.sqlite', 'Owner part changed'),
    ('fit_tasks/leaf_000000000/geometry.gds', 'Resume task product changed'),
])
def test_collect_rejects_changed_input(tmp_path, relative, error):
    case = collect_case(tmp_path)
    root, output, *_ = case
    with (root / relative).open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(RuntimeError, match=error):
        collect_finished(case)
    assert not output.exists()


@pytest.mark.parametrize('missing', [False, True])
def test_compact_geometry_rejects_missing_or_changed_frame(tmp_path, missing):
    case = collect_case(tmp_path)
    _, output, _, _, _, identity = case
    collect_finished(case)
    container = output / 'builders/plane000/geometry.gds'
    if missing:
        container.unlink()
        error, message = FileNotFoundError, None
        verify_failure = pytest.raises(FileNotFoundError)
    else:
        with closing(IndexedInput(output)) as reader:
            reader.read('faces', 0, 1)
            ref = reader.db.execute("select ref from spans where array='faces' and lo=0").fetchone()[0]
        _, _, data = frame_info(ref, verify=True)
        with container.open('r+b') as stream:
            stream.seek(data)
            stream.write(b'X')
        error, message = RuntimeError, 'Geometry frame checksum differs'
        verify_failure = pytest.raises(RuntimeError, match='Builder container changed')
    for factory in (GeometryReader, IndexedInput):
        with closing(factory(output)) as reader, pytest.raises(error, match=message):
            reader.read('faces', 0, 1)
    with verify_failure:
        sharded.verify_publication(output, identity)
    adoption = identify_adopted({'indexed_geometry': output})
    with pytest.raises(RuntimeError, match='Builder container changed'):
        validate_adoption('geometry', adoption, (2, 2, 'none', 1), {}, SimpleNamespace(field_filter=None))


def test_compact_geometry_rejects_unindexed_chunk(tmp_path):
    case = collect_case(tmp_path)
    _, output, _, _, _, identity = case
    collect_finished(case)
    index = output / 'index.sqlite'
    catalog = output / 'geometry.json'
    complete = output / 'sharded_geometry_complete.json'
    with closing(sqlite3.connect(index)) as db:
        db.execute("delete from builder_frames where path like '%/z'")
        db.commit()
    metadata = load(catalog)
    metadata['index_sha256'] = sha256_file(index)
    dump(catalog, metadata)
    receipt = load(complete)
    for path in (index, catalog):
        receipt['products'][path.name] = sha256_file(path)
    dump(complete, receipt)
    with closing(GeometryReader(output)) as reader, pytest.raises(RuntimeError, match='Missing builder frame'):
        reader.read('faces', 0, 1)
    with pytest.raises(RuntimeError, match='Missing builder frame'):
        sharded.verify_publication(output, identity)
    adoption = identify_adopted({'indexed_geometry': output})
    with pytest.raises(RuntimeError, match='Missing builder frame'):
        validate_adoption('geometry', adoption, (2, 2, 'none', 1), {}, SimpleNamespace(field_filter=None))


def test_legacy_geometry_reads_and_checks_leaf_manifest(tmp_path):
    root = tmp_path / 'legacy'
    path = 'builders/plane000/owners/o000/leaf'
    faces = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    FrameWriter(root).write(path, dict(faces=faces, logical_ids=np.arange(3)), {})
    leaf = root / path / 'complete.json'
    index = root / 'index.sqlite'
    with closing(sqlite3.connect(index)) as db:
        db.executescript('''create table chunks(name,lo,hi,owner,path,key,ids_key,count,sequence);
                            create table leaf_hashes(path,sha256);''')
        db.execute('insert into chunks values(?,?,?,?,?,?,?,?,?)',
                   ('faces', 0, 3, 0, path, 'faces', 'logical_ids', 3, 0))
        db.execute('insert into leaf_hashes values(?,?)', (path, sha256_file(leaf)))
        db.commit()
    dump(root / 'geometry.json', dict(schema=GEOMETRY_SCHEMAS[0], N=2, E=2, symmetry='none', field_periods=1,
                                     index_sha256=sha256_file(index),
                                     arrays=dict(faces=dict(shape=[3, 2], dtype=faces.dtype.str))))
    adoption = identify_adopted({'indexed_geometry': root})
    validate_adoption('geometry', adoption, (2, 2, 'none', 1), {}, SimpleNamespace(field_filter=None))
    with closing(GeometryReader(root)) as reader:
        np.testing.assert_array_equal(reader.read('faces', 1, 3), faces[1:])
    leaf.write_bytes(leaf.read_bytes() + b' ')
    with closing(GeometryReader(root)) as reader, pytest.raises(RuntimeError, match='Leaf manifest changed'):
        reader.read('faces', 0, 1)


@pytest.mark.parametrize('legacy_schema', [False, True])
def test_serial_index_binds_builder_and_fit_frames(tmp_path, legacy_schema):
    _, _, m, plan, _, _ = collect_case(tmp_path)
    serial = tmp_path / 'serial'
    legacy = tmp_path / 'legacy'
    face_values = dict(faces=np.array([[0, 1]]), wall=np.array([[0, 0.5]]),
                       face_splice_provenance=np.array([1], np.uint8))

    if legacy_schema:
        face_values['H'] = np.array([1.0])

    def fit(_m, keys):
        return dict(keys=np.array(keys), ncol=np.ones(len(keys), dtype=np.int64))

    with closing(Writer(serial, m, plan)) as writer:
        writer.part_start('plane000')
        writer.emit('leaf', face_values, [0], [0])
        geometry = writer.finish_serial(fit)
    if legacy_schema:
        for filename, schema in [('geometry.json', 'drbx.geometry.partitioned.v3'),
                                 ('parallel_geometry_reader.json', 'drbx.parallel.geometry_reader.v2')]:
            catalog = serial / filename
            dump(catalog, dict(load(catalog), schema=schema))
    else:
        assert {'H', 'moments', 'centroid'}.isdisjoint(geometry['arrays'])
    old = FrameWriter(legacy)
    old.write('builders/plane000/owners/o000/leaf', dict(face_values, logical_ids=np.array([0])),
              dict(owner=0, count=1))
    old.write('fits/leaf_000000000', fit(m, [0, 1]), dict(stage='fits'))
    assert (serial / 'geometry.gds').read_bytes() == (legacy / 'geometry.gds').read_bytes()
    assert load(serial / 'fit_manifest.json')['geometry_index_sha256'] == geometry['index_sha256']
    with closing(GeometryReader(serial)) as reader, closing(IndexedInput(serial)) as q:
        reader.verify_containers()
        q.identity()
        for name, values in face_values.items():
            np.testing.assert_array_equal(reader.read(name, 0, 1), values)
            np.testing.assert_array_equal(q.read(name, 0, 1), values)


@pytest.mark.parametrize('workers', [2, 4, 5])
def test_plane_observations_use_available_workers(workers):
    slots = {_shard_schedule.slot_for(dict(kind='observe', plane=k), 4, workers) for k in range(4)}
    assert len(slots) == min(workers, 4)


def test_source_rounds_count_reused_and_fresh_rays(tmp_path, monkeypatch):
    for name in ('attempts', 'plans', 'workers'):
        (tmp_path / name).mkdir()
    made = []

    def execute(task, private, target):
        kind = task['kind']
        made.append(task['output'])
        if kind == 'metric_pack':
            write_metric_pack(target, task['identity'], ((bounds, {}) for bounds in task['bounds']))
            return {}, [], 0
        assert kind == 'observe'
        FrameWriter(private).write('.', dict(tris=np.zeros((1, 3), dtype=int)), {})
        return {}, ['complete.json', 'geometry.gds'], 2

    def submit(function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    monkeypatch.setattr(_shard_schedule, '_worker', SimpleNamespace(execute=execute, rays={}), raising=False)
    monkeypatch.setattr(_shard_schedule, '_stats', dict(tasks=0, task_wall_seconds=0), raising=False)
    monkeypatch.setattr(_shard_schedule, '_started', monotonic(), raising=False)
    monkeypatch.setattr(_shard_schedule, '_receipt', tmp_path / 'workers/lane-0.json', raising=False)
    m = dict(N=2, replication_periods=1)
    with closing(Scheduler(tmp_path, SimpleNamespace(workers=1), m, 'source-build')) as scheduler:
        observations = [dict(kind='observe', output=f'source/p{k:03d}/observation', plane=k)
                        for k in range(2)]
        commit(tmp_path, scheduler.tasks('source_observations', observations)[0], execute)
        with patch.object(scheduler.pools[0], 'submit', side_effect=submit):
            sources, rays = sharded.source_rounds(scheduler, tmp_path, 2)
        markers = [marker for base in sources for marker in base.rglob('job_complete.json')]
        assert len(markers) == 2 and len(made) == 4
        assert rays == sum(load(marker)['new_rays'] for marker in markers) == 4
        assert all((base / 'metric.sqlite').is_file() for base in sources)
        assert load(tmp_path / 'plans/source_observations.done')['reused'] == 1
        with patch.object(scheduler.pools[0], 'submit', side_effect=AssertionError('Reused task dispatched')):
            assert sharded.source_rounds(scheduler, tmp_path, 2) == (sources, rays)
