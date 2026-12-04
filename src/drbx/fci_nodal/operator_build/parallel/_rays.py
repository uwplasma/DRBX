"""Local exact-key lookup and ordered dispatch of dense field-line tracing."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import cache, lru_cache, partial
from hashlib import sha256
from itertools import islice
import json
import math
import multiprocessing
import re

import numpy as np

from ._ray_archive import PlaneRayArchive
from ._geometry import TAU
from ...geometry_build.parallel_geometry_reader import FrameReader
from ...geometry_build.trace_rays import sample

SIZES = (8, 16, 128)
STEPS = 64


def key(q, d):
    return sha256(np.asarray(q, dtype='<f8').tobytes()
                  + np.asarray(d, dtype='<f8').tobytes()).hexdigest()


def batch_size(n, workers):
    return next((s for s in SIZES if s >= math.ceil(n / workers)), 128)


def _initialize_trace_worker(tracer, evaluator_factory):
    global _trace, _evaluator
    _trace, _evaluator = tracer, evaluator_factory()


def trace_pool(workers, tracer, evaluator_factory):
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'),
                               initializer=_initialize_trace_worker, initargs=(tracer, evaluator_factory))


def _trace_batch(seeds, delta, size, extrema):
    _evaluator.trace_batch_size = size
    _evaluator.beta_min, _evaluator.beta_max, _evaluator.max_u = extrema
    result = _trace(_evaluator, seeds, delta, steps=STEPS)
    return result, (_evaluator.beta_min, _evaluator.beta_max, _evaluator.max_u)


def _fan_flux_batch(options, triangles, eta, barycentric, weights):
    from ._polygon_kernels import _triangle_kernels
    from .geometry_plane import fan_flux_block

    kernels, _ = _triangle_kernels(options)
    _evaluator.beta_min, _evaluator.beta_max, _evaluator.max_u = np.inf, -np.inf, 0.
    return fan_flux_block(kernels, _evaluator, triangles, eta, barycentric, weights)


def fan_chunks(pool, options, blocks, eta, barycentric, weights):
    from ._polygon_kernels import ordered_chunks

    def submit(triangles):
        return pool.submit(_fan_flux_batch, options, triangles, eta, barycentric, weights)

    return ordered_chunks(blocks, submit, options.workers)


def merge_extrema(ev, extrema):
    beta_min, beta_max, max_u = extrema
    ev.beta_min = min(ev.beta_min, beta_min)
    ev.beta_max = max(ev.beta_max, beta_max)
    ev.max_u = max(ev.max_u, max_u)
    if ev.beta_min * ev.beta_max <= 0:
        raise ValueError('B^eta zero or sign change')


class RayCache:
    """Record dense traces in per-plane frames and replay the committed call prefix."""

    def __init__(self, root, options, tracer, *, identity, replay_only=False, check_memory=None):
        self.root = root
        self.options = options
        self.check_memory = check_memory
        self.tracer = tracer
        self.replay_only = replay_only
        self._pool = None
        self.entries = {}
        self._plane_archive = None
        self._replay = deque()
        self._committed_bytes = {}
        self._frame_reader = FrameReader()
        self.ledger = dict(new_rays=0, cap=options.max_rays, calls=[],
                           identity=json.loads(json.dumps(identity, allow_nan=False)))
        journal = self.root / 'ledger.json'
        if journal.is_file():
            if check_memory is not None:
                check_memory(4 * journal.stat().st_size, 'checkpoint index')
            saved = json.loads(journal.read_text())
            if saved.get('identity') != self.ledger['identity'] or saved['cap'] != self.ledger['cap']:
                raise ValueError('Ray checkpoint inputs differ from the requested build')
            # A later ray can become a candidate barycentre for an earlier wall
            # row. Rebuild every stage against the same prefix it originally saw.
            self._replay.extend(saved['calls'])
        elif replay_only:
            raise FileNotFoundError(f'Polygon replay requires the completed ray ledger at {journal}')
        else:
            if self.root.exists() and any(p.name != 'ledger.json.tmp' for p in self.root.iterdir()):
                raise ValueError('Ray checkpoint directory contains files without a ledger')
            self._write_ledger(self.ledger)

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

    def _write_ledger(self, ledger):
        if self.replay_only:
            raise RuntimeError('Cannot write a read-only polygon checkpoint')
        self.root.mkdir(parents=True, exist_ok=True)
        pending = self.root / 'ledger.json.tmp'
        pending.write_text(json.dumps(ledger, separators=(',', ':'), allow_nan=False))
        pending.replace(self.root / 'ledger.json')

    def _append_call(self, call):
        replacement = dict(self.ledger, new_rays=self.ledger['new_rays'] + call['rays'],
                           calls=[*self.ledger['calls'], call])
        self._write_ledger(replacement)
        self.ledger = replacement
        self._index_call(call)

    @contextmanager
    def tracing(self, evaluator_factory):
        """Keep each spawned worker's evaluator and compiled kernels for the route."""
        if self.options.workers == 1:
            yield
            return
        pool = trace_pool(self.options.workers, self.tracer, evaluator_factory)
        self._pool = pool
        try:
            yield
        finally:
            self._pool = None
            pool.shutdown(cancel_futures=True)

    def _trace_missing(self, ev, seeds, delta, missing, size, width):
        batches = ((lo, missing[lo:lo + width]) for lo in range(0, len(missing), width))
        if self._pool is None:
            for lo, ids in batches:
                yield lo, ids, self.tracer(ev, seeds[ids], delta[ids], steps=STEPS)
            return

        # These accumulators affect validation only. Merge worker extrema in
        # serial batch order to retain the sign check across worker boundaries.
        extrema = ev.beta_min, ev.beta_max, ev.max_u

        def submit(lo, ids):
            return lo, ids, self._pool.submit(_trace_batch, seeds[ids], delta[ids], size, extrema)

        pending = deque(submit(lo, ids) for lo, ids in islice(batches, self.options.workers))
        for lo, ids in batches:
            pending.append(submit(lo, ids))
            yield self._collect_batch(ev, pending.popleft())
        while pending:
            yield self._collect_batch(ev, pending.popleft())

    @staticmethod
    def _collect_batch(ev, batch):
        lo, ids, future = batch
        result, extrema = future.result()
        merge_extrema(ev, extrema)
        return lo, ids, result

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

    @lru_cache(maxsize=8)
    def _file(self, location):
        return self._read_batch(location)

    def _read_batch(self, location, fields=None):
        filename, offset, size, checksum = location
        frame = dict(path=self.root / filename, offset=offset, bytes=size, sha256=checksum)
        return self._frame_reader.get_frame(frame, fields, True, buffered=True)

    def lookup(self, seed, delta):
        return self._lookup(seed, delta, self._file)

    def field_reader(self, *fields):
        """Read selected archive members once per reader, for read-only scans."""
        @cache
        def load_file(location):
            return self._read_batch(location, fields)

        return partial(self._lookup, load_file=load_file)

    def _lookup(self, seed, delta, load_file):
        q = np.array(seed, float)
        q[1:] %= TAU
        location = self.entries.get(key(q, delta))
        if location is None:
            return None
        filename, index = location
        return {name: array[index] for name, array in load_file(filename).items()}

    def _find_cached(self, keys):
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
            selected = {field: array[indices] for field, array in frame.items()}
            for i, name in enumerate(names):
                found[name] = {field: column[i] for field, column in selected.items()}
        return found, missing

    def trace_cached(self, ev, seeds, delta, label):
        if self.check_memory is not None:
            # Two directions, dense frame views and the contiguous observation
            # returned to clipping. The index includes digest strings and row offsets.
            dense_bytes = 4 * len(seeds) * (STEPS * 4 * 3 + 16) * 8
            self.check_memory(dense_bytes + 384 * len(self.entries), f'trace call {label}')
        seeds = np.array(seeds, float)
        seeds[:, 1:] %= TAU
        delta = np.broadcast_to(delta, (len(seeds),)).copy()
        keys = [key(q, d) for q, d in zip(seeds, delta)]
        if not len(seeds):
            return dict(seed=seeds, delta=delta, history=np.empty((0, STEPS, 4, 3)),
                        hit=np.empty(0, bool), wall=np.empty((0, 3)), wall_length=np.empty(0))
        found, missing = self._find_cached(keys)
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
            observations, _ = self._find_cached([keys[i] for i in missing])
            found.update(observations)
            missing = []
        if missing:
            if self.replay_only:
                raise ValueError(f'Polygon replay has no committed rays for {label!r}')
            if self._plane_archive is None:
                raise RuntimeError('A tracing call must belong to a polygon plane')
            self.check_call_budget(len(missing))
            workers = self.options.trace_sizing_workers
            size = batch_size(len(missing), workers)
            width = size * max(1, min(4, math.ceil(math.ceil(len(missing) / size) / workers)))
            ev.trace_batch_size = size
            batches = []
            for lo, ids, actual in self._trace_missing(ev, seeds, delta, missing, size, width):
                actual.update(seed=seeds[ids], delta=delta[ids])
                ordinal = len(budget['calls'])
                batch = self._plane_archive.append(ordinal, lo, actual)
                batch_keys = [keys[i] for i in ids]
                batches.append(dict(batch, keys=batch_keys))
                for index, cache_key in enumerate(batch_keys):
                    found[cache_key] = {name: data[index] for name, data in actual.items()}
            call = dict(label=label, rays=len(missing), batch_size=size, batches=batches,
                        identity_segment=None)
            self._plane_archive.flush()
            self._append_call(call)
        return {name: np.array([found[k][name] for k in keys]) for name in found[keys[0]]}

    def trace_sides(self, ev, seeds, deltas, labels):
        return [self.trace_cached(ev, seeds, delta, label) for delta, label in zip(deltas, labels)]
