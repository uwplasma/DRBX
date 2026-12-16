"""Canonical source ordering and weighted cylindrical face quadrature."""
import numpy as np
import pytest

from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec
from drbx.fci_nodal.geometry_build.indexed import IndexedGeometry
from drbx.fci_nodal.geometry_build.indexed_kernels import quadrature_values
from drbx.fci_nodal.geometry_build.options import GeometryOptions
from tests.fci_nodal.support.backend import enable_x64


def test_toroidal_refinement_preserves_transverse_dual_cells():
    from drbx.fci_nodal.geometry_build.dual_cells import build

    coarse, *base = build(16, eta_planes=16)
    fine, *refined = build(16, eta_planes=32)
    assert fine.n_eta == 32 and fine.deta == coarse.deta / 2
    for before, after in zip(base, refined, strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("symmetry,nfp", [("nfp", 2), ("none", 2)])
def test_canonical_geometry_reads_preserve_caller_order(symmetry, nfp):
    options = GeometryOptions(planes=4, resolution=4, symmetry=symmetry, field_periods=nfp, field_filter=EtaFilterSpec(nfp=nfp))
    polygon = np.arange(22.).reshape(2, 11)
    wall = np.arange(30.).reshape(3, 10)
    copies = nfp if symmetry == "nfp" else 1
    planes = options.planes // copies
    blocks = []
    expected = [polygon]
    for k in range(planes):
        rows = np.arange(k * 11.).reshape(-1, 11)
        rows[:, :2] = 1
        rows[:, 4] %= 2 * np.pi
        blocks.append(rows)
        for period in range(copies):
            actual = period * planes + k
            block = rows.copy()
            block[:, 0] += 10 * actual
            block[:, 1] += 10 * ((actual + 1) % 4)
            block[:, 4] = (rows[:, 4] + period * 2 * np.pi / nfp) % (2 * np.pi)
            expected.append(block)
    geom = IndexedGeometry(options, 10, polygon, wall, blocks)
    expected = np.concatenate(expected)
    ids = np.r_[np.arange(len(expected))[::-1], 0, 0, 1]
    np.testing.assert_array_equal(geom.take("faces", ids), expected[ids])
    np.testing.assert_array_equal(geom.take("face_splice_provenance", ids), ids >= len(polygon))
    np.testing.assert_array_equal(geom.read("wall", 0, len(wall)), wall)
    samples = [geom.read("faces", lo, hi) for lo, hi in geom.ranges("faces", 3)]
    np.testing.assert_array_equal(np.concatenate(samples), expected)
    with pytest.raises(IndexError):
        geom.take("faces", [-1])


def test_metric_face_quadrature_preserves_area_and_field_projection():
    records = np.zeros((2, 10))
    records[:, -1] = [3., 2.]
    records[:, 2:4] = [[0, .5], [-.75, 0]]
    def field(q):
        A = np.broadcast_to(np.diag([2., 3., 4.]), (len(q), 3, 3))
        B = np.broadcast_to([1., 0., -2.], (len(q), 3))
        return q, A, B, np.full(len(q), 4.)
    with enable_x64():
        q, mu, valid = quadrature_values(records, np.ones(2, bool), .75, field)
    assert np.all(valid)
    np.testing.assert_allclose(q, [[.5, np.pi/2, .75], [.75, np.pi, .75]])
    np.testing.assert_allclose(mu, [72., 32.])


def test_indexed_quadrature_is_identical_when_neighbor_tiles_have_more_faces():
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from drbx.fci_nodal.geometry_build.indexed_kernels import IndexedKernels

    def evaluate(q):
        jac = jnp.broadcast_to(jnp.eye(3), (len(q), 3, 3))
        field = jnp.column_stack((jnp.cos(q[:, 1]), q[:, 0], jnp.sin(q[:, 0]) + 1.))
        return q, jac, field, jnp.linalg.norm(field, axis=1)

    rng = np.random.default_rng(177)
    rows = rng.uniform(.1, .6, size=(101, 10))
    context = SimpleNamespace(evaluator=SimpleNamespace(fn=evaluate))
    with enable_x64():
        inputs = (jnp.asarray(rows), jnp.arange(len(rows)), jnp.ones(len(rows), bool),
                  jnp.asarray(rows[:, -1]), .71)
        kernel = jax.jit(lambda size, *args: IndexedKernels._quadrature(context, size, *args),
                         static_argnums=0)
        expected, counts = kernel(128, *inputs)
        actual, other_counts = kernel(2048, *inputs)
        np.testing.assert_array_equal(counts, [len(rows), 0, 0])
        np.testing.assert_array_equal(other_counts, counts)
        np.testing.assert_array_equal(actual[:len(rows)], expected[:len(rows)])


def test_tile_query_counts_overflow_and_keeps_canonical_ids():
    import jax
    import jax.numpy as jnp
    from drbx.fci_nodal.geometry_build.tile_candidates import TileCandidates

    centers = np.random.default_rng(9).uniform(-1, 1, (120, 2))
    corners = centers - .12, centers + .12
    lows = np.array([[-1., -1.], [-.25, -.25], [2., 2.], corners[1][11]])
    highs = np.array([[1., 1.], [.25, .25], [3., 3.], corners[1][11]])
    with enable_x64():
        index = TileCandidates(*corners)
        for capacity in (2, 120):
            ids, counts = jax.jit(jax.vmap(lambda a, b: index.query(a, b, capacity)))(
                jnp.asarray(lows), jnp.asarray(highs))
            for i, (lo, hi) in enumerate(zip(lows, highs, strict=True)):
                expected = np.flatnonzero(((corners[1] >= lo-1e-13) & (corners[0] <= hi+1e-13)).all(1))
                assert counts[i] == len(expected)
                if len(expected) <= capacity:
                    np.testing.assert_array_equal(ids[i, :len(expected)], expected)


@pytest.mark.parametrize("steps", [3, 4])
def test_compact_midpoint_matches_dense_hit_and_hermite_sample(steps):
    import jax.numpy as jnp
    from types import SimpleNamespace
    from drbx.fci_nodal.geometry_build.compiled_fieldline_tracer import _make

    def field(q):
        B = jnp.broadcast_to(jnp.array([.5, .1, 1.]), q.shape)
        return q, jnp.broadcast_to(jnp.eye(3), (len(q), 3, 3)), B, jnp.linalg.norm(B, axis=1)

    with enable_x64():
        ev = SimpleNamespace(_evaluate=field)
        seeds = jnp.array([[.3, .4, 6.2], [.99, .8, 6.2], [.94, .3, 0.]])
        delta = jnp.array([-.2, .2, .2])
        args = seeds, delta, jnp.inf, -jnp.inf, 0., 6.
        dense, checks = _make(ev, steps)(*args)
        (valid, point), compact_checks = _make(ev, steps, midpoint=True)(*args)
        (short_valid, short_point), short_checks = _make(ev, steps, midpoint=True, stop_at_midpoint=True)(*args)
        np.testing.assert_array_equal(compact_checks, checks)
        np.testing.assert_array_equal(short_valid, valid)
        np.testing.assert_array_equal(short_point, point)
        assert short_checks[-1] == 0
        segment = steps // 2
        frac = steps * .5 - segment
        expected = np.einsum('c,ncd->nd', np.array([1., frac, frac**2, frac**3]),
                             dense['history'][:, segment])
        np.testing.assert_allclose(point, expected, rtol=0., atol=2e-15)
        t = abs((dense['wall'][:, 2]-seeds[:, 2]+np.pi) % (2*np.pi)-np.pi)/abs(delta)
        np.testing.assert_array_equal(valid, np.where(dense['hit'], t, 1.) >= .5)
        assert valid.any() and not valid.all()


def test_midpoint_only_checks_the_interval_it_traces():
    import jax.numpy as jnp
    from types import SimpleNamespace
    from drbx.fci_nodal.geometry_build.compiled_fieldline_tracer import _make

    def field(q):
        position = jnp.where(q[:, 2:] > .17, jnp.nan, q)
        B = jnp.broadcast_to(jnp.array([0., .1, 1.]), q.shape)
        return position, jnp.broadcast_to(jnp.eye(3), (len(q), 3, 3)), B, jnp.linalg.norm(B, axis=1)

    with enable_x64():
        ev = SimpleNamespace(_evaluate=field)
        full = _make(ev, 4, midpoint=True)
        short = _make(ev, 4, midpoint=True, stop_at_midpoint=True)
        seeds = jnp.array([[.4, .3, 0.]])
        args = jnp.array([.2]), jnp.inf, -jnp.inf, 0., 6.
        _, full_checks = full(seeds, *args)
        _, short_checks = short(seeds, *args)
        assert full_checks[-1] == 1 and short_checks[-1] == 0
        _, early_checks = short(seeds.at[:, 2].set(.1), *args)
        assert early_checks[-1] == 1


@pytest.mark.parametrize("devices", [1, 2])
def test_reused_midpoints_match_tile_traces_across_waves(devices):
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.geometry_build.indexed_kernels import IndexedKernels, topology

    if len(jax.local_devices(backend="cpu")) < devices:
        pytest.skip("Requires two CPU devices")

    def field(q):
        B = jnp.column_stack((.4 + .1 * jnp.sin(q[:, 2]), .1 + .1 * q[:, 0], jnp.ones(len(q))))
        return q, jnp.broadcast_to(jnp.eye(3), (len(q), 3, 3)), B, jnp.linalg.norm(B, axis=1)

    # Adjacent tiles reference each other's vertices, including across waves.
    angles = np.arange(9) * (2 * np.pi / 9)
    xy = np.column_stack((np.cos(angles), np.sin(angles))) * np.linspace(.4, .99, 9)[:, None]
    triangles = (np.arange(9)[:, None] + np.arange(3)) % 9
    options = GeometryOptions(planes=16, trace_substeps=4)
    square = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    tiles = [square], np.array([0]), square.min(0)[None], square.max(0)[None]
    view = SimpleNamespace(_evaluate=field, beta_min=np.inf, beta_max=-np.inf)
    with enable_x64(), build_mesh(devices) as mesh:
        shared = topology(xy, triangles, mesh, 1)
        fallback = topology(xy, triangles, mesh, 1, cache_budget=0)
        assert not fallback.trace_batches and fallback.cache_bytes == 0
        assert not topology(xy, triangles, mesh, len(triangles)).trace_batches
        assert 1 < len(shared.trace_batches) < len(shared.waves)
        kernels = IndexedKernels(view, options, mesh, tiles)
        sharding = shared.waves[0][0].sharding
        for plane in (0, 3):
            eta = jax.device_put(np.full(devices, (plane + 1) * kernels.hop), sharding)
            cache = kernels.plane_observations(shared.trace_batches, eta)
            stored_flags, stored_points = map(np.asarray, cache)
            stored_flags = stored_flags.ravel()
            stored_points = stored_points.reshape(-1, stored_points.shape[-1])
            for wave, direct in zip(shared.waves, fallback.waves, strict=True):
                assert direct[-1] is None
                active = np.asarray(direct[4]).any(axis=1)
                direct_flags, direct_points, _ = kernels.observations(direct[0], eta)
                cached_flags, cached_points = kernels._lookup(wave[-1], *cache)
                ids = np.asarray(wave[-1])
                np.testing.assert_array_equal(cached_flags, stored_flags[ids])
                np.testing.assert_array_equal(cached_points, stored_points[ids])
                np.testing.assert_array_equal(np.asarray(cached_flags)[active], np.asarray(direct_flags)[active])
                cached_crossings, _ = kernels.crossings(wave[2], cached_flags)
                direct_crossings, _ = kernels.crossings(direct[2], direct_flags)
                np.testing.assert_array_equal(np.asarray(cached_crossings)[active], np.asarray(direct_crossings)[active])

                cached = np.asarray(cached_points)[active]
                retraced = np.asarray(direct_points)[active]
                unchanged_columns = [0, 1, 6]
                np.testing.assert_array_equal(cached[..., unchanged_columns], retraced[..., unchanged_columns])
                # Repacking the same vertices can change the seed norm by a last bit on JAX 0.5.3.
                np.testing.assert_allclose(cached[..., 2:6], retraced[..., 2:6], rtol=0, atol=1e-15, equal_nan=False)


def test_sharded_index_reads_virtual_periods_without_reordering():
    import jax
    from types import SimpleNamespace
    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.operator_build.parallel.assemble_joint import PeriodicPolygonFaces

    d = min(len(jax.local_devices()), 2)
    options = GeometryOptions(planes=4, resolution=4, symmetry="nfp", field_periods=2,
                              field_filter=EtaFilterSpec(nfp=2))
    source = [np.ones((2, 11)), np.ones((3, 11))]
    context = SimpleNamespace(copies=2, period_angle=np.pi, gu=SimpleNamespace(P=10), N=4, NP=2)
    with enable_x64(), build_mesh(d):
        poly = PeriodicPolygonFaces([jax.device_put(np.arange(22.).reshape(2, 11))], context)
        index = IndexedGeometry(options, 10, poly, np.empty((0, 10)), source)
        assert index.face_period_planes == 2
        assert list(index.source_face_ranges(rows=2)) == [(0, 2), (4, 6), (8, 10), (10, 11)]
        base = np.array([0, 4, 8, 1, 5, 10, 8])
        rotated = index.period_face_ids(base, 1)
        np.testing.assert_array_equal(rotated, [2, 6, 11, 3, 7, 13, 11])
        rows = index.take_sharded("faces", rotated)
        assert len(rows.addressable_shards) == d
        expected = np.asarray(index.take("faces", base))
        actual = np.asarray(rows)[:len(base)]
        np.testing.assert_array_equal(actual[:, :2], (expected[:, :2] + 20) % 40)
        np.testing.assert_allclose(actual[:, 4], (expected[:, 4] + np.pi) % (2*np.pi))

        for columns in ((0, 1, 4), (5, 6, 7, 8, 9, 10), (4, 0, 4)):
            subset = index.take_columns("faces", rotated, columns)
            np.testing.assert_array_equal(subset, np.asarray(rows)[:, columns])
            assert len(subset.addressable_shards) == d
        empty = index.take_columns("wall", [], (0, 2))
        assert empty.shape == (0, 2)
