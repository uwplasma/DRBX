"""Check that fine polygon hand-out preserves canonical results."""
import numpy as np

from drbx.fci_nodal.operator_build.parallel import _polygon_kernels as polygon
from drbx.fci_nodal.operator_build.parallel._rays import trace_pool
from drbx.fci_nodal.options import PolygonBuildOptions


def test_polygon_children_keep_triangle_moments_and_overlap_order():
    options = PolygonBuildOptions()
    shared = polygon.bind(options, None)
    tiles = shared.arc_tiles()
    quads, tile_owners, _ = tiles
    lows = np.array([q.min(0) for q in quads])
    highs = np.array([q.max(0) for q in quads])

    def full_scan(low, high):
        return np.flatnonzero(np.all(highs >= low - 1e-13, axis=1) &
                              np.all(lows <= high + 1e-13, axis=1))

    reference_tiles = quads, tile_owners, full_scan
    xy = np.array([[.950, .032], [.966, .033], [.960, .062]])
    p = dict(xy=np.repeat(xy[None], 260, axis=0))
    p['maps'] = np.repeat(p['xy'][:, :, None, :], 2, axis=2)
    selected = np.arange(len(p['xy'])) % 2 != 0

    with trace_pool(2, None, dict) as pool:
        for c in range(4):
            chunks = list(polygon.triangle_chunks(pool, options, 2, c, range(len(p['xy'])), p, .5))
            actual = [item for moments, _ in chunks for item in moments]
            area, bary, point = shared.moment(xy, np.eye(3), 'half')
            for row, expected in zip(actual, [(area, bary, point)] * len(p['xy']), strict=True):
                for value, ref in zip(row, expected, strict=True):
                    assert np.asarray(value).tobytes() == np.asarray(ref).tobytes()
            actual = [row for _, rows in chunks for row in rows]
            expected = []
            if c != 3:
                assert list(shared.intersections(xy, p['maps'][0], c, tiles))
                for i in range(len(p['xy'])):
                    for owners, poly in shared.intersections(xy, p['maps'][i], c, reference_tiles):
                        area, bary, point = shared.moment(xy, poly, 'half')
                        expected.append((i, owners, area, bary, polygon.seeds(point[None], .5)[0], poly))
            for row, ref in zip(actual, expected, strict=True):
                assert row[:2] == ref[:2]
                for value, target in zip(row[2:], ref[2:], strict=True):
                    assert np.asarray(value).tobytes() == np.asarray(target).tobytes()
        chunks = polygon.triangle_chunks(pool, options, 2, 0, np.flatnonzero(selected), p, None)
        actual = [row for _, rows in chunks for row in rows]
        expected = shared.overlaps(p, 0, reference_tiles, selected)
        for row, ref in zip(actual, expected, strict=True):
            assert row[:2] == ref[:2]
            for value, target in zip(row[2:], ref[2:], strict=True):
                assert np.asarray(value).tobytes() == np.asarray(target).tobytes()


def test_wall_fan_cache_preserves_order_extrema_and_input_identity(tmp_path):
    from types import SimpleNamespace

    import pytest

    from drbx.fci_nodal.geometry_build.clipping_primitives import cross
    from drbx.fci_nodal.operator_build.parallel.driver import PolygonState
    from drbx.fci_nodal.operator_build.parallel._rays import merge_extrema
    from drbx.fci_nodal.operator_build.parallel._repair import seeds
    from drbx.fci_nodal.operator_build.parallel.geometry_plane import _wall_fan_fluxes

    def evaluator():
        return SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)

    calls = []

    def metric(ev, points):
        calls.append(len(points))
        beta = 1. + points.sum(axis=1)
        merge_extrema(ev, (beta.min(), beta.max(), points[:, 0].max()))
        return {'B': np.column_stack((beta, beta, beta)), 'J': np.ones(len(beta))}

    state = PolygonState()
    context = SimpleNamespace(fan_chunks=None, evaluator=evaluator(), load=state.load, save=state.save,
                              has=state.__contains__,
                              transform=lambda x, kind: (x, np.ones(x.shape[:-1])),
                              seeds=seeds, metric_chunks=metric, gu=SimpleNamespace(cross=cross),
                              BQ=np.eye(3), WQ=np.full(3, 1./3),
                              BQ8=np.full((1, 3), 1./3), WQ8=np.ones(1))
    path = tmp_path/'flux.npz'
    fans = np.array([[[.5, .1], [.52, .12], [.47, .16]],
                     [[.7, .2], [.74, .22], [.66, .25]]])
    # An existing two-rule cache carries mixed extrema from both point sets.
    state.save(path, signature='previous-two-rule-cache', fluxes=np.ones((2, 2)),
             extrema=[-4., -2., 1.])
    original = _wall_fan_fluxes(context, path, fans, .25)
    extrema = vars(context.evaluator).copy()
    assert calls == [2]

    calls.clear()
    context.evaluator = evaluator()
    cached = _wall_fan_fluxes(context, path, fans.copy(), .25)
    np.testing.assert_array_equal(cached, original)
    assert vars(context.evaluator) == extrema and not calls

    context.evaluator.beta_min = -1.
    with pytest.raises(ValueError, match='sign change'):
        _wall_fan_fluxes(context, path, fans, .25)
    assert not calls

    context.evaluator = evaluator()
    reordered = _wall_fan_fluxes(context, path, fans[::-1], .25)
    np.testing.assert_array_equal(reordered, original[::-1])
    assert calls == [2]
    calls.clear()
    _wall_fan_fluxes(context, path, fans[::-1], .5)
    context.WQ8 = np.array([.5])
    _wall_fan_fluxes(context, path, fans[::-1], .5)
    assert calls == [2, 2]
    calls.clear()
    assert _wall_fan_fluxes(context, path, fans[:0], .5).shape == (0,)
    assert not calls

class _WallFanTestField:
    def __init__(self):
        self.beta_min, self.beta_max, self.max_u = np.inf, -np.inf, 0.

    def __call__(self, points):
        radial = points[:, 0]
        beta = radial * np.exp(radial)
        field = np.column_stack((np.zeros_like(beta), np.zeros_like(beta), beta))
        jacobian = np.broadcast_to(np.eye(3), (len(beta), 3, 3))
        return field, beta, jacobian, points


def test_wall_flux_workers_match_serial_and_order16_reference():
    from scipy.special import roots_legendre
    from drbx.fci_nodal.operator_build.parallel._rays import fan_chunks
    from drbx.fci_nodal.operator_build.parallel.geometry_plane import fan_flux_block

    options = PolygonBuildOptions(workers=2)
    shared = polygon.bind(options, None)
    x, w = roots_legendre(8)
    u = (x[:, None] + 1.) / 2.
    v = u.T
    bary = np.stack(np.broadcast_arrays(1.-u, u*(1.-v), u*v), axis=-1).reshape(-1, 3)
    weights = (w[:, None] * w[None, :] * u / 4.).ravel()
    tri = np.array([[.44,.02], [.51,.04], [.47,.09]])
    fans = tri + np.linspace(0.,.2,53)[:, None, None]
    blocks = [fans[i:i+24] for i in range(0,len(fans),24)]
    with trace_pool(2, None, _WallFanTestField) as pool:
        results = list(fan_chunks(pool, options, iter(blocks), .75, bary, weights))
    for block, (actual, extrema) in zip(blocks, results, strict=True):
        expected, local = fan_flux_block(shared, _WallFanTestField(), block, .75, bary, weights)
        reference, _ = fan_flux_block(shared, _WallFanTestField(), block, .75, shared.BQ, shared.WQ)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(extrema, local)
        np.testing.assert_allclose(actual, reference, rtol=5e-14, atol=0.)
        assert np.all(actual > 0)
