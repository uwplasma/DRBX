"""Dense polygon checkpoints, worker ordering and refinement selection."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.fci_nodal.support.backend import enable_x64


def _stub_trace(evaluator, seeds, delta, *, steps, mesh=None):
    evaluator.beta_min = min(evaluator.beta_min, float(seeds[:, 0].min()))
    evaluator.beta_max = max(evaluator.beta_max, float(seeds[:, 0].max()))
    evaluator.max_u = max(evaluator.max_u, float(seeds[:, 0].max()))
    return {'endpoint': seeds + delta[:, None],
            'batch_size': np.full(len(seeds), evaluator.trace_batch_size),
            'steps': np.full(len(seeds), steps)}


def test_polygon_trace_dispatch_keeps_batch_and_ledger_order(runtime_module, tmp_path):
    from functools import partial
    from types import SimpleNamespace

    ray_cache = runtime_module('operator_build.parallel._rays').RayCache
    option_type = runtime_module().PolygonBuildOptions
    make_evaluator = partial(SimpleNamespace, beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    seeds = np.column_stack((np.arange(1., 41.) / 50., np.zeros((40, 2))))
    import jax
    from jax.sharding import Mesh

    roots = [tmp_path/'serial', tmp_path/'parallel']
    observations = []
    for root, workers in zip(roots, (1, 3), strict=True):
        devices = jax.local_devices()[:workers]
        mesh = Mesh(np.asarray(devices), ('ray',)) if len(devices) > 1 else None
        cache = ray_cache(root, option_type(trace_batch_size=8), _stub_trace,
                          identity='fixed', trace_mesh=mesh)
        evaluator = make_evaluator()
        with cache.plane_archive('trace', 0):
            first = cache.trace_cached(evaluator, seeds[:29], .1, 'first')
            second = cache.trace_cached(evaluator, seeds[20:], .1, 'second')
        observations.append((first, second, cache.book(), vars(evaluator)))
    for before, after in zip(observations[0][:2], observations[1][:2], strict=True):
        assert before.keys() == after.keys()
        for name in before:
            np.testing.assert_array_equal(before[name], after[name])
    assert observations[0][2:] == observations[1][2:]
    serial, parallel = ({path.name: path.read_bytes() for path in root.iterdir()}
                        for root in roots)
    assert serial == parallel


@pytest.mark.parametrize(
    "count, devices, cap, steps, memory, expected",
    [
        (95, 1, None, 16, None, 64),
        (481, 8, None, 16, None, 64),
        (95, 8, None, 16, None, 16),
        (481, 8, 19, 16, None, 19),
        (481, 1, 256, 16, None, 256),
        (481, 4, None, 16, 8 << 20, 32),
        (481, 4, None, 8, 8 << 20, 64),
    ],
)
def test_polygon_batch_selection_uses_mesh_cap_and_trace_memory(
        runtime_module, tmp_path, count, devices, cap, steps, memory, expected):
    from drbx.fci_nodal.operator_build.parallel._rays import RayCache
    from drbx.fci_nodal.operator_build.parallel.driver import PolygonState

    options = runtime_module().PolygonBuildOptions(trace_substeps=steps, trace_batch_size=cap)
    mesh = SimpleNamespace(size=devices) if devices > 1 else None
    state = PolygonState(memory)
    cache = RayCache(tmp_path, options, _stub_trace, identity="fixed", trace_mesh=mesh,
                     check_memory=state.require if memory is not None else None)
    evaluator = SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    seeds = np.column_stack((np.arange(count) / 512, np.zeros((count, 2))))
    with cache.plane_archive("trace", 0):
        result = cache.trace_cached(evaluator, seeds, .1, "first")
    cache.close()
    np.testing.assert_array_equal(result["endpoint"], seeds + .1)
    assert np.all(result["batch_size"] == expected)
    assert cache.book()["calls"][0]["batch_size"] == expected


def test_ray_mesh_preserves_dense_output_and_rejects_cross_shard_sign_change():
    import jax
    import jax.numpy as jnp
    from drbx.fci_nodal.geometry_build.compiled_fieldline_tracer import trace

    devices = jax.local_devices(backend='cpu')[:2]
    if len(devices) < 2:
        pytest.skip('Requires two CPU devices on the ray mesh')
    mesh = jax.sharding.Mesh(np.array(devices), ('ray',))

    def evaluate(points):
        radius, theta, _ = points.T
        field = jnp.stack((jnp.full_like(radius, .1), jnp.zeros_like(radius),
                           jnp.where(theta < 2., 1., -1.)), axis=1)
        jac = jnp.broadcast_to(jnp.eye(3), (len(points), 3, 3))
        return points, jac, field, jnp.linalg.norm(field, axis=1)

    def evaluator():
        return SimpleNamespace(_evaluate=evaluate, beta_min=np.inf, beta_max=-np.inf,
                               max_u=0., trace_batch_size=8)

    serial, sharded = evaluator(), evaluator()
    seeds = np.column_stack((np.linspace(.5, .999, 19), np.ones((19, 2))))
    expected = trace(serial, seeds, .1, steps=4)
    actual = trace(sharded, seeds, .1, steps=4, mesh=mesh)
    larger = evaluator()
    larger.trace_batch_size = 16
    larger_result = trace(larger, seeds, .1, steps=4, mesh=mesh)
    assert 0 < actual['hit'].sum() < len(seeds)
    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])
        np.testing.assert_array_equal(larger_result[name], expected[name])
    assert (sharded.beta_min, sharded.beta_max, sharded.max_u) == (
        serial.beta_min, serial.beta_max, serial.max_u)

    # Opposite signs on two individually valid shards must still fail.
    seeds[8:16, 1] = 3.
    sharded.beta_min, sharded.beta_max = np.inf, -np.inf
    with pytest.raises(ValueError, match=r'B\^eta zero or sign change'):
        trace(sharded, seeds[:16], .1, steps=4, mesh=mesh)


def test_polygon_trace_reads_each_archive_once_per_observation(runtime_module, tmp_path, monkeypatch):
    rays = runtime_module('operator_build.parallel._rays')
    options = runtime_module().PolygonBuildOptions()
    cache = rays.RayCache(tmp_path, options, _stub_trace, identity='fixed')
    evaluator = SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    seeds = np.column_stack((np.arange(1., 21.)/21, np.zeros((20, 2))))
    for offset in range(10):
        with cache.plane_archive('trace', offset):
            cache.trace_cached(evaluator, seeds[[offset, offset+10]], .1, 'priming')

    reads = []
    decode = cache._frame_reader.get_frame

    def record(frame, fields, verify, *, buffered):
        reads.append((frame['path'].name, fields))
        return decode(frame, fields, verify, buffered=buffered)

    monkeypatch.setattr(cache._frame_reader, 'get_frame', record)
    request = seeds[np.r_[np.arange(20), [0, 19]]]
    observed = cache.trace_cached(evaluator, request, .1, 'observation')
    np.testing.assert_array_equal(observed['endpoint'], request + .1)
    filenames = [f'{i:08d}_trace_p{i:04d}.gds' for i in range(10)]
    assert reads == [(name, None) for name in filenames]

    reads.clear()
    reader = cache.field_reader('endpoint')
    for seed in request:
        got = reader(seed, .1)
        assert got.keys() == {'endpoint'}
        np.testing.assert_array_equal(got['endpoint'], seed + .1)
    assert reader([.99, 0., 0.], .1) is None
    assert reads == [(name, ('endpoint',)) for name in filenames]
    cache.close()


def test_packed_ray_restart_reads_committed_prefix_and_detects_damage(runtime_module, tmp_path):
    rays = runtime_module('operator_build.parallel._rays')
    options = runtime_module().PolygonBuildOptions(trace_substeps=8)
    cache = rays.RayCache(tmp_path, options, _stub_trace, identity='fixed')
    ev = SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    seeds = np.column_stack((np.arange(1., 41.)/41., np.zeros((40, 2))))
    with cache.plane_archive('trace_plane', 0):
        first = cache.trace_cached(ev, seeds, .1, 'first')
        cache.trace_cached(ev, seeds, .1, 'cached')
    np.testing.assert_array_equal(first['steps'], np.full(len(seeds), 8))
    cache.close()
    reopened = rays.RayCache(tmp_path, cache.options, None, identity='fixed')
    with reopened.plane_archive('trace_plane', 0):
        again = reopened.trace_cached(ev, seeds, .1, 'first')
    for name, array in first.items():
        np.testing.assert_array_equal(again[name], array)
    assert reopened.book()['new_rays'] == len(seeds)
    packed, = reopened.root.glob('*.gds')
    reopened.close()
    # Damage one byte inside the frame payload, retaining its header and trailer.
    ref = reopened.book()['calls'][0]['batches'][-1]
    with packed.open('r+b') as stream:
        stream.seek(ref['offset'] + ref['bytes'] - 41)
        value = stream.read(1)
        stream.seek(-1, 1)
        stream.write(bytes([value[0] ^ 1]))
    with pytest.raises(RuntimeError, match='checksum'):
        reopened.field_reader('endpoint')(seeds[-1], .1)
    reopened.close()


def test_polygon_bisection_option_reaches_geometry(runtime_module):
    opts = runtime_module('options')
    geometry = runtime_module('geometry_build')
    polygon = opts.PolygonBuildOptions(boundary_bisections=6)
    assert geometry.GeometryOptions.for_polygon(polygon).clip_bisections == 6
    with pytest.raises(ValueError, match='clip_bisections must match'):
        geometry.GeometryOptions.for_polygon(polygon, clip_bisections=12)
    assert geometry.GeometryOptions().bisections == opts.PolygonBuildOptions().bisections == 12
    assert geometry.GeometryOptions(resolution=32).bisections == opts.PolygonBuildOptions(resolution=32).bisections == 10


def test_geometry_field_refuses_incompatible_table(runtime_module):
    from dataclasses import replace

    geometry = runtime_module('geometry_build')
    spec = runtime_module('evaluators.eta_filtered_field').EtaFilterSpec()
    options = geometry.GeometryOptions(field_filter=spec)
    inputs = dict(evaluator=SimpleNamespace(filter_spec=spec),
                  polygon_faces=np.empty((0, 11)), polygon_wall=np.empty((0, 10)))
    with enable_x64():
        with pytest.raises(ValueError, match='configured filtered field'):
            geometry.build_indexed_geometry(replace(options, field_filter=replace(spec, max_harmonic_per_period=2)), **inputs)
        with pytest.raises(ValueError, match='field-period counts differ'):
            geometry.build_indexed_geometry(replace(options, field_periods=1), **inputs)


def test_refinement_selects_in_scope_residuals(runtime_module, tmp_path):
    diagnostics = runtime_module('operator_build.parallel.diagnostics')
    state = runtime_module('operator_build.parallel.driver').PolygonState()
    predicates = runtime_module('operator_build.parallel._classes')
    cells = np.array([[.2, .3, 0., .1], [.50, .55, 0., .1], [.65, .70, 0., .1],
                      [.75, .80, 0., .1], [.90, .95, 0., .1]])
    gu = SimpleNamespace(P=len(cells), build=lambda: (None, cells))
    context = SimpleNamespace(N=4, NP=1, TAU=2*np.pi, HOP=1, RINGS=2, copies=4, period_angle=1,
                              disk_angles=4, out=tmp_path, gu=gu, load=state.load, dump=state.__setitem__, save=state.save,
                              log=None, book=None, sectors=None, cut=None, in_triangles=None, stats=None,
                              point_in_segments=predicates.point_in_segments,
                              segment_in_cell=predicates.segment_in_cell)
    owner = np.arange(len(cells))
    geometry = dict(faces=np.column_stack((owner, owner)), face_flux=np.array([80, 80, 99, 96, 97]),
                    wall=np.array([[4]]), wall_flux=np.array([1]), wall_side=np.array([-1]), wall_kind=np.array([2]))
    state.save(tmp_path/'arrays/geometry_0', **geometry)
    state.save(tmp_path/'arrays/phi_0', phi=np.full(len(cells), 100.))
    # The traced boundary encloses cells 0 and 1. Cell 2 is exactly at the 1% threshold.
    ring = np.array([[.6, 0], [0, .6], [-.6, 0], [0, -.6]])
    state.save(tmp_path/'plane_data/midpoint_trace_vertices_0', classes=np.zeros(4), maps=np.stack((ring,ring), axis=1))
    select = diagnostics.bind(context)['select_refinement']
    select()
    plan = tmp_path/'plane_data/refinement_targets'
    expected = [dict(plane=0, cell=3, side=-1, residual=.04), dict(plane=0, cell=3, side=1, residual=.04),
                dict(plane=0, cell=4, side=1, residual=.03)]
    assert state[plan] == expected
    assert not list(tmp_path.iterdir())
    state.save(tmp_path/'arrays/geometry_0', **dict(geometry, face_flux=np.full(len(cells), 100.)))
    select()
    assert state[plan] == []

def test_partial_replay_keeps_plane_prefix_and_hides_future_barycentres(tmp_path, runtime_module):
    from types import SimpleNamespace
    from drbx.fci_nodal.operator_build.parallel._rays import RayCache

    options = runtime_module().PolygonBuildOptions()
    evaluator = SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    seeds = np.array([[.2, 0., 0.], [.4, 0., 0.], [.6, 0., 0.]])
    cache = RayCache(tmp_path, options, _stub_trace, identity='metric A')
    with cache.plane_archive('trace', 1):
        for i in range(2):
            cache.trace_cached(evaluator, seeds[i:i+1], .1, str(i))
    cache.close()
    packed, = tmp_path.glob('*.gds')
    prefix = packed.read_bytes()
    journal = tmp_path/'calls.journal'
    with journal.open('ab') as stream:
        stream.write(b'partial call')
    with packed.open('ab') as stream:
        stream.write(b'uncommitted frame')
    replay = RayCache(tmp_path, replace(options, trace_batch_size=1), _stub_trace, identity='metric A')
    with replay.plane_archive('trace', 1):
        for i in range(3):
            assert replay.lookup(seeds[i], .1) is None
            result = replay.trace_cached(evaluator, seeds[i:i+1], .1, str(i))
            np.testing.assert_array_equal(result['endpoint'], seeds[i:i+1] + .1)
            assert result['batch_size'][0] == (8 if i < 2 else 1)
    replay.check_replay_complete()
    replay.close()
    assert set(tmp_path.iterdir()) == {packed, tmp_path/'calls.journal'}
    assert packed.read_bytes().startswith(prefix)
    assert replay.book()['new_rays'] == 3
    with pytest.raises(ValueError, match='checkpoint inputs differ'):
        RayCache(tmp_path, options, _stub_trace, identity='metric B')

def test_read_only_replay_preserves_missing_and_partial_checkpoints(runtime_module, tmp_path):
    from drbx.fci_nodal.operator_build.parallel._rays import RayCache

    options = runtime_module().PolygonBuildOptions()
    absent = tmp_path / 'absent'
    with pytest.raises(FileNotFoundError, match='ray ledger'):
        RayCache(absent, options, None, identity='A', replay_only=True)
    assert not absent.exists()
    fresh = RayCache(tmp_path, options, _stub_trace, identity='A')
    ev = SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    seeds = np.array([[.2, 0., 0.], [.4, 0., 0.]])
    with fresh.plane_archive('trace', 0):
        fresh.trace_cached(ev, seeds[:1], .1, 'prefix')
    fresh.close()
    snapshot = {p: p.read_bytes() for p in tmp_path.iterdir()}
    replay = RayCache(tmp_path, options, None, identity='A', replay_only=True)
    with replay.plane_archive('trace', 0):
        replay.trace_cached(ev, seeds[:1], .1, 'prefix')
        with pytest.raises(ValueError, match='no committed rays'):
            replay.trace_cached(ev, seeds[1:], .1, 'missing')
    replay.close()
    assert snapshot == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_polygon_budget_accounts_for_mesh_and_retained_inputs(runtime_module):
    from dataclasses import replace
    from drbx.fci_nodal.operator_build.parallel.driver import PolygonState, _polygon_budget

    options = runtime_module().PolygonBuildOptions()
    payload = {'coefficients': np.zeros(128)}
    table = SimpleNamespace(values=np.zeros((17, 32)))
    with pytest.raises(MemoryError, match='requires approximately .* available 100 bytes'):
        _polygon_budget(options, payload, table, 100, 4)
    state = _polygon_budget(options, payload, table, 1 << 30, 4)
    assert state.budget < _polygon_budget(options, payload, table, 1 << 30, 1).budget
    assert 0 < state.budget < 1 << 30
    state = PolygonState(4096)
    state.save('first', data=np.arange(128))
    with pytest.raises(MemoryError, match='retained products, available 4096 bytes'):
        state.save('second', data=np.zeros(512))
    assert set(state) == {'first'}
    state.discard('first')
    assert state.retained_bytes == 0
