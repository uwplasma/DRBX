"""Exercise geometry collection with committed owner, source and fit products."""

from concurrent.futures import Future
from contextlib import closing
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from drbx.fci_nodal._hashing import sha256_file
from drbx.fci_nodal.geometry_build import _shard_schedule, sharded
from drbx.fci_nodal.geometry_build._metric_packs import write_metric_pack
from drbx.fci_nodal.geometry_build._shard_schedule import Scheduler, commit
from drbx.fci_nodal.geometry_build.indexed_output import Writer
from drbx.fci_nodal.geometry_build.reader import GeometryReader
from drbx.fci_nodal.geometry_build.storage import FrameWriter, arrays, dump, load


def collect_case(attempt):
    output = attempt / 'indexed'
    root = attempt / 'indexed.shard-work'
    for name in ('attempts', 'plans'):
        (root / name).mkdir(parents=True)
    identity = 'geometry-build'
    m = dict(N=2, replication_periods=1, field_periods=1, symmetry='none',
             fingerprint='configuration', filter_spec=SimpleNamespace(as_dict=lambda: {}))
    plan = dict(N=2, E=2, NN=4, K=2, p=1, plane_nodes=2, storage_bins=2,
                polygon_prefix=2, coverage=[], ad_per_period=[2, 2], physical_wall_rows=0)
    dump(root / 'assembly_plan.json', plan)
    dump(root / 'build.json', dict(identity=identity))
    parts = [
        dict(kind='plane', output='parts/plane000', plane=0),
        dict(kind='polygon', output='parts/polygon_000000000000', bounds=[0, 1]),
        dict(kind='physical_wall', output='parts/wall_000000000000', bounds=[0, 0]),
    ]

    def owner(task, private, target):
        with closing(Writer(private, m, plan, published_root=target)) as writer:
            writer.part_start(target.name)
            rows = {'plane': [(0, 1, 'z'), (1, 2, 'a')], 'polygon': [(2, 3, 'p')]}
            for lo, hi, label in rows.get(task['kind'], []):
                writer.emit(label, dict(faces=np.array([[lo, hi]])), [lo], [lo // 2])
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
    assert load(root / 'plans/fits.done') == {'tasks': 1, 'reused': 1}
    assert not (output / 'source').exists()
    marker = root / 'source/p000/clip/leaf_000000000/job_complete.json'
    assert load(marker)['new_rays'] == 3
    assert marker.stat().st_nlink == 1
    census = 'census/p000/job_complete.json'
    assert (root / census).samefile(output / census)
    gds = 'builders/plane000/geometry.gds'
    assert (root / 'parts/plane000' / gds.split('/')[-1]).samefile(output / gds)
    assert not (output / 'builders/wall_000000000000').exists()
    with closing(GeometryReader(output)) as reader:
        np.testing.assert_array_equal(reader.read('faces', 0, 3), [[0, 1], [1, 2], [2, 3]])
        rows = list(reader.db.execute('select path,sequence from chunks order by sequence'))
        assert [(path.rsplit('/', 1)[-1], sequence) for path, sequence in rows] == [
            ('z', 0), ('a', 1), ('p', 2),
        ]
    np.testing.assert_array_equal(arrays(output / 'fits/leaf_000000000')['keys'], np.arange(4))
    before = file_hashes(output)
    output.rename(tmp_path / 'first')
    collect_finished(case)
    assert file_hashes(output) == before


@pytest.mark.parametrize('relative, error', [
    ('parts/plane000/index.sqlite', 'Owner part changed'),
    ('parts/plane000/builders/plane000/owners/o000/a/complete.json', 'Owner leaf changed'),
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
        values = dict(tris=np.zeros((1, 3), dtype=int)) if kind == 'observe' else dict(owner=np.zeros(1, dtype=int))
        FrameWriter(private).write('.', values, {})
        return {}, ['complete.json', 'geometry.gds'], 2

    def submit(function, *args):
        future = Future()
        future.set_result(function(*args))
        return future

    monkeypatch.setattr(_shard_schedule, '_worker', SimpleNamespace(execute=execute, rays={}), raising=False)
    monkeypatch.setattr(_shard_schedule, '_stats', dict(tasks=0, task_wall_seconds=0), raising=False)
    monkeypatch.setattr(_shard_schedule, '_started', monotonic(), raising=False)
    monkeypatch.setattr(_shard_schedule, '_receipt', tmp_path / 'workers/lane-0.json', raising=False)
    m = dict(N=2, replication_periods=2)
    with closing(Scheduler(tmp_path, SimpleNamespace(workers=1), m, 'source-build')) as scheduler:
        descriptors = [dict(kind='source_plan', output=f'source/p000/q3_{sign}/plan',
                            plane=0, base='source/p000', order=3, sign=sign) for sign in (1, -1)]
        commit(tmp_path, scheduler.tasks('source_q3_plans', descriptors)[0], execute)
        with patch.object(scheduler.pools[0], 'submit', side_effect=submit):
            sources, rays = sharded.source_rounds(scheduler, tmp_path, 1)
        markers = list(sources[0].rglob('job_complete.json'))
        assert len(markers) == 9 and len(made) == 10
        assert rays == sum(load(marker)['new_rays'] for marker in markers) == 18
        assert made.count('source/p000/metric/pack_000000000') == 1
        assert (sources[0] / 'metric.sqlite').is_file()
        assert load(tmp_path / 'plans/source_q3_plans.done')['reused'] == 1
        with patch.object(scheduler.pools[0], 'submit', side_effect=AssertionError('Reused task dispatched')):
            assert sharded.source_rounds(scheduler, tmp_path, 1) == (sources, rays)
