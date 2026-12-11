"""Local exact-key lookup and ordered dispatch of dense field-line tracing."""

from contextlib import contextmanager
from functools import cache, lru_cache, partial
from hashlib import sha256
import json
import math
import re

import numpy as np

from ._ray_archive import PlaneRayArchive
from ._ray_journal import RayJournal
from ._geometry import TAU
from ...geometry_build.parallel_geometry_reader import FrameReader
from ...geometry_build.trace_rays import sample, observations

_AUTO_BATCH_LIMIT = 64
_CHECKPOINT_SIZES = (8, 16, 128)
_MAX_CHECKPOINT_ROWS = 4 * _CHECKPOINT_SIZES[-1]
_READ_CACHE_FRAMES = 8


def key(q, d):
    return sha256(np.asarray(q, dtype='<f8').tobytes()
                  + np.asarray(d, dtype='<f8').tobytes()).hexdigest()


def lookup_key(seed, delta):
    q = np.array(seed, float)
    q[1:] %= TAU
    return key(q, delta)


def _checkpoint_width(count, sizing_workers):
    """Keep the established frame sizing policy for reading and writing archives."""
    target = math.ceil(count / sizing_workers)
    size = next((s for s in _CHECKPOINT_SIZES if s >= target), _CHECKPOINT_SIZES[-1])
    return size * min(4, math.ceil(target / size))


def merge_extrema(ev, extrema):
    beta_min, beta_max, max_u = extrema
    ev.beta_min = min(ev.beta_min, beta_min)
    ev.beta_max = max(ev.beta_max, beta_max)
    ev.max_u = max(ev.max_u, max_u)
    if ev.beta_min * ev.beta_max <= 0:
        raise ValueError('B^eta zero or sign change')


class RayCache:
    """Record dense traces in per-plane frames and replay the committed call prefix."""

    def __init__(self, root, options, tracer, *, identity, replay_only=False, check_memory=None, trace_mesh=None, make_fit=None):
        self.root = root
        self.options = options
        self.check_memory = check_memory
        self.tracer = tracer
        self.replay_only = replay_only
        self.trace_mesh = trace_mesh
        self.entries = {}
        self._plane_archive = None
        self._committed_bytes = {}
        self._frame_reader = FrameReader()
        self.ledger = dict(new_rays=0, cap=options.max_rays, calls=[],
                           identity=json.loads(json.dumps(identity, allow_nan=False)))
        header = dict(identity=self.ledger['identity'], cap=options.max_rays)
        self._journal = RayJournal(root, header, replay_only, check_memory, make_fit)
        # Replay exposes exactly the keys visible at the original call boundary.
        self._replay = self._journal.calls

    def _index_call(self, call):
        for batch in call['batches']:
            self._committed_bytes[batch['file']] = batch['offset'] + batch['bytes']
            location = (batch['file'], batch['offset'], batch['bytes'], batch['sha256'])
            for index, cache_key in enumerate(batch['keys']):
                self.entries[cache_key] = (location, index)

    @contextmanager
    def plane_archive(self, phase, plane):
        writer = PlaneRayArchive(self.root, phase, plane, len(self.ledger['calls']), self._committed_bytes)
        self._plane_archive = writer
        try:
            yield
        finally:
            self._plane_archive = None
            writer.close()

    def check_replay_complete(self):
        if self._replay:
            raise ValueError(f'Build ended with {len(self._replay)} unmatched ray checkpoint calls')

    def close(self):
        self._file.cache_clear()
        self._frame_reader.close()

    def _append_call(self, call):
        if self.replay_only or self._replay:
            raise RuntimeError('Cannot extend this ray checkpoint')
        self._journal.append(len(self.ledger['calls']), call)
        self.ledger['calls'].append(call)
        self.ledger['new_rays'] += call['rays']
        self._index_call(call)

    def _batch_size(self, count, row_bytes, retained_bytes, label):
        lanes = self.trace_mesh.size if self.trace_mesh is not None else 1
        target = math.ceil(count / lanes)
        maximum = self.options.trace_batch_size or _AUTO_BATCH_LIMIT
        size = min(maximum, max(8, 1 << (target - 1).bit_length()))
        if self.check_memory is None:
            return size
        while True:
            # The trace pads its last batch and can use one device for a short tail.
            active = 1 if count <= size else lanes
            workspace = 4 * active * size * row_bytes
            try:
                self.check_memory(retained_bytes + workspace, f'trace batch {label}')
                return size
            except MemoryError:
                if size == 1:
                    raise
                size //= 2

    def _trace_missing(self, ev, seeds, delta, missing, size, width):
        mesh = self.trace_mesh
        wave = size if mesh is None else mesh.size * size
        trace = self.tracer if mesh is None else partial(self.tracer, mesh=mesh)
        for start in range(0, len(missing), wave):
            ids = missing[start:start + wave]
            result = trace(ev, seeds[ids], delta[ids], steps=self.options.trace_substeps)
            # Read addressable buffers in canonical order. Each dense frame is
            # materialized once for its writer, including frames spanning shards.
            shards = {}
            for name, array in result.items():
                if hasattr(array, "addressable_shards"):
                    shards[name] = sorted(((s.index[0].start or 0, np.asarray(s.data))
                                           for s in array.addressable_shards if not s.replica_id),
                                          key=lambda entry: entry[0])
                else:
                    shards[name] = [(0, array)]
            for offset in range(0, len(ids), width):
                end = min(offset + width, len(ids))
                frame = {}
                for name, pieces in shards.items():
                    slices = [data[max(0, offset-a):min(len(data), end-a)] for a, data in pieces
                              if a < end and a + len(data) > offset]
                    frame[name] = slices[0] if len(slices) == 1 else np.concatenate(slices)
                yield start + offset, ids[offset:end], frame

    def book(self):
        return self.ledger

    def check_call_budget(self, count):
        budget = self.book()
        assert budget['new_rays'] + count <= budget['cap'], (
            'ray cap', budget['new_rays'], count, budget['cap'])

    def check_projection_budget(self, count):
        budget = self.book()
        if budget['new_rays'] + count > budget['cap']:
            raise RuntimeError('plane_seeded_wall_rows unit projection exceeds cap before bisection')

    def plane_charged(self, k, prefix=''):
        return sum(c['rays'] for c in self.book()['calls'] if c['label'].startswith(prefix)
                   and re.search(r'(?:half|plane|strip)' + str(k) + r'(?!\d)', c['label']))

    @lru_cache(maxsize=_READ_CACHE_FRAMES)
    def _file(self, location):
        return self._read_batch(location)

    def _read_batch(self, location, fields=None):
        filename, offset, size, checksum = location
        frame = dict(path=self.root / filename, offset=offset, bytes=size, sha256=checksum)
        return self._frame_reader.get_frame(frame, fields, True, buffered=True)

    def lookup(self, seed, delta):
        return self._lookup(seed, delta, self._file)

    def has_ray(self, seed, delta):
        """Check current lookup visibility without loading its dense frame."""
        return lookup_key(seed, delta) in self.entries

    def field_reader(self, *fields):
        """Read selected archive members once per reader, for read-only scans."""
        @cache
        def load_file(location):
            return self._read_batch(location, fields)

        return partial(self._lookup, load_file=load_file)

    def _lookup(self, seed, delta, load_file):
        location = self.entries.get(lookup_key(seed, delta))
        if location is None:
            return None
        filename, index = location
        return {name: array[index] for name, array in load_file(filename).items()}

    def _find_cached(self, keys, *, wall_quadrature=False):
        """Read each occupied frame once, retaining only the requested rows."""
        groups, found, missing = {}, {}, []
        for index, cache_key in enumerate(keys):
            if cache_key in found:
                continue
            found[cache_key] = None
            entry = self.entries.get(cache_key)
            if entry is None:
                missing.append(index)
            else:
                location, row = entry
                groups.setdefault(location, []).append((cache_key, row))
        for location, requested in groups.items():
            names, indices = zip(*requested)
            frame = self._file(location)
            indices = np.asarray(indices, dtype=np.intp)
            selected = observations({field: array[indices] for field, array in frame.items()},
                                    wall_quadrature=wall_quadrature)
            for i, name in enumerate(names):
                found[name] = {field: column[i] for field, column in selected.items()}
        return found, missing

    def trace_cached(self, ev, seeds, delta, label, *, wall_quadrature=False):
        row_bytes = (self.options.trace_substeps * 4 * 3 + 16) * 8
        retained_bytes = 0
        if self.check_memory is not None and len(seeds):
            # Replay may read frames written with a different device count or batch limit.
            cache_bytes = _READ_CACHE_FRAMES * _MAX_CHECKPOINT_ROWS * row_bytes
            observation_bytes = len(seeds) * (1024 if wall_quadrature else 768)
            index_bytes = 384 * (len(self.entries) + len(seeds))
            retained_bytes = cache_bytes + observation_bytes + index_bytes
            self.check_memory(retained_bytes, f'trace call {label}')
        seeds = np.array(seeds, float)
        seeds[:, 1:] %= TAU
        delta = np.broadcast_to(delta, (len(seeds),)).copy()
        keys = [key(q, d) for q, d in zip(seeds, delta)]
        if not len(seeds):
            result = dict(seed=seeds, delta=delta, midpoint=np.empty((0, 3)),
                          hit=np.empty(0, bool), wall=np.empty((0, 3)), wall_length=np.empty(0))
            if wall_quadrature:
                result["wall_samples"] = np.empty((0, 8, 3))
            return result
        found, missing = self._find_cached(keys, wall_quadrature=wall_quadrature)
        budget = self.book()
        if missing and self._replay:
            call = self._replay.popleft()
            ordered_keys = [k for batch in call['batches'] for k in batch['keys']]
            if (call['label'] != label or call['rays'] != len(missing)
                    or ordered_keys != [keys[i] for i in missing]):
                raise ValueError(f'Ray checkpoint stream diverged at trace call {label!r}')
            self._index_call(call)
            budget['calls'].append(call)
            budget['new_rays'] += call['rays']
            replayed, _ = self._find_cached([keys[i] for i in missing], wall_quadrature=wall_quadrature)
            found.update(replayed)
            missing = []
        if missing:
            if self.replay_only:
                raise ValueError(f'Polygon replay has no committed rays for {label!r}')
            if self._plane_archive is None:
                raise RuntimeError('A tracing call must belong to a polygon plane')
            self.check_call_budget(len(missing))
            size = self._batch_size(len(missing), row_bytes, retained_bytes, label)
            width = _checkpoint_width(len(missing), self.options.trace_sizing_workers)
            ev.trace_batch_size = size
            batches = []
            for lo, ids, actual in self._trace_missing(ev, seeds, delta, missing, size, width):
                actual.update(seed=seeds[ids], delta=delta[ids])
                ordinal = len(budget['calls'])
                batch = self._plane_archive.append(ordinal, lo, actual)
                batch_keys = [keys[i] for i in ids]
                batches.append(dict(batch, keys=batch_keys))
                compact = observations(actual, wall_quadrature=wall_quadrature)
                for index, cache_key in enumerate(batch_keys):
                    found[cache_key] = {name: data[index] for name, data in compact.items()}
            call = dict(label=label, rays=len(missing), batch_size=size, batches=batches,
                        identity_segment=None)
            self._plane_archive.flush()
            self._append_call(call)
        return {name: np.array([found[k][name] for k in keys]) for name in found[keys[0]]}

    def trace_sides(self, ev, seeds, deltas, labels):
        return [self.trace_cached(ev, seeds, delta, label) for delta, label in zip(deltas, labels)]
