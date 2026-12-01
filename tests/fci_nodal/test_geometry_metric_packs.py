"""Check private metric pack layout, leaf parity, and interrupted commits."""

from contextlib import closing
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from drbx.fci_nodal.geometry_build import _shard_jobs, _shard_schedule
from drbx.fci_nodal.geometry_build._metric_packs import (
    METRIC_PACK_LEAVES, metric_checkpoint, metric_leaves, metric_pack_jobs,
)
from drbx.fci_nodal.geometry_build.numerics import metric_task
from drbx.fci_nodal.geometry_build.storage import FrameWriter, arrays


def clip_jobs(plane, count):
    base = Path('source')/f'p{plane:03d}'
    return [dict(kind='clip', output=base/'clip'/f'leaf_{lo:09d}', plane=plane,
                 observation=str(base/'observation'), bounds=[lo, min(lo + 8, count)])
            for lo in range(0, count, 8)]


def clipped_values(bounds):
    lo, hi = bounds
    count = hi - lo if hi - lo == 8 else 0
    records = np.zeros((count, 9))
    records[:, 2] = 1.
    records[:, 3] = np.arange(count)/10
    return dict(records=records, areas=np.linspace(1., 2., count),
                source_triangle=np.arange(lo, lo + count),
                record_key=np.zeros((count, 4), np.int64),
                polygon_topology=np.empty((0, 5), np.int64),
                clip_counts=np.array([[count, 0, 0, 0, 0, count]], np.int64))


def evaluate(points):
    count = len(points)
    magnetic = np.ones((count, 3))
    return magnetic, np.ones(count), np.broadcast_to(np.eye(3), (count, 3, 3)), points


def test_metric_pack_descriptors_keep_plane_and_leaf_bounds():
    clips = clip_jobs(0, 8 * METRIC_PACK_LEAVES + 3) + clip_jobs(1, 9)
    first, last, other_plane = metric_pack_jobs(clips)
    assert first['bounds'] == [task['bounds'] for task in clips[:METRIC_PACK_LEAVES]]
    assert last['bounds'] == [[8 * METRIC_PACK_LEAVES, 8 * METRIC_PACK_LEAVES + 3]]
    assert other_plane['bounds'] == [[0, 8], [8, 9]]
    assert other_plane['output'] == Path('source/p001/metric/pack_000000000')


def test_metric_pack_leaves_match_legacy_and_resume(tmp_path, monkeypatch):
    root = tmp_path/'sharded'
    for directory in ('attempts', 'plans'):
        (root/directory).mkdir(parents=True)
    clips = clip_jobs(0, 8 * METRIC_PACK_LEAVES + 3)
    source = root/'source/p000'
    FrameWriter(source/'observation').write('.', dict(tris=np.empty((0, 3))), {})
    namespace = dict(HOP=.1, build=lambda: (None, np.arange(1)),
                     locate=lambda points, _: np.zeros(len(points), np.int64))
    monkeypatch.setattr(_shard_jobs, 'context', lambda _: (namespace, evaluate))
    monkeypatch.setattr(_shard_jobs, 'clipping_context', lambda observation, _: observation)
    monkeypatch.setattr(_shard_jobs, 'clip_leaf', lambda _, bounds: clipped_values(bounds))
    options = SimpleNamespace(workers=1, compiled_clipping=False)
    config = dict(N=2, replication_periods=1, files={})
    jobs = _shard_jobs.Jobs(root, options, config)
    legacy = tmp_path/'legacy'
    writer = FrameWriter(legacy)
    for task in clips:
        leaf = task['output'].name
        writer.write(f'clip/{leaf}', clipped_values(task['bounds']), {})
        values = metric_task(namespace, evaluate, 0, arrays(legacy/'clip'/leaf))
        writer.write(f'metric/{leaf}', values, {})

    with closing(_shard_schedule.Scheduler(root, options, config, 'test')) as scheduler:
        first, last = scheduler.tasks('source_metric_packs', metric_pack_jobs(clips))
        assert _shard_schedule.commit(root, last, jobs.execute) == 0
        checkpoint = metric_checkpoint(root/first['output'])
        assert checkpoint == metric_checkpoint(root/last['output'])
        connect = sqlite3.connect

        class InterruptedConnection(sqlite3.Connection):
            def commit(self):
                assert self.in_transaction
                assert self.execute('SELECT count(*) FROM packs').fetchone() == (2,)
                raise InterruptedError('test interruption before pack publication')

        with monkeypatch.context() as failed:
            failed.setattr(sqlite3, 'connect',
                           lambda *args, **kwargs: connect(*args, factory=InterruptedConnection, **kwargs))
            with pytest.raises(InterruptedError, match='before pack publication'):
                _shard_schedule.commit(root, first, jobs.execute)

        marker = _shard_schedule.completed_record(root, last)
        assert marker['new_rays'] == 0
        assert _shard_schedule.completed_record(root, first) is None
        assert _shard_schedule.commit(root, first, jobs.execute) == 0
        assert _shard_schedule.completed_record(root, last) == marker
        assert sorted(path.name for path in source.iterdir()) == ['metric.sqlite', 'observation']

    for (name, actual), (prior_name, expected) in zip(
        metric_leaves(source), metric_leaves(legacy), strict=True,
    ):
        assert name == prior_name
        assert actual.keys() == expected.keys()
        for key, prior in expected.items():
            assert (actual[key].dtype, actual[key].shape, actual[key].tobytes()) == (
                prior.dtype, prior.shape, prior.tobytes(),
            )
    name, filtered = next(metric_leaves(source, ['source_triangle']))
    assert name == 'leaf_000000000'
    assert filtered.keys() == {'source_triangle'}
    with closing(sqlite3.connect(checkpoint)) as db:
        db.execute('UPDATE packs SET manifest=? WHERE name=?', ('{}', Path(last['output']).name))
        db.commit()
    with pytest.raises(RuntimeError, match='Resume task product changed'):
        _shard_schedule.completed_record(root, last)
