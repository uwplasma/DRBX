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
    from drbx.fci_nodal.operator_build.parallel import _io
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

    context = SimpleNamespace(evaluator=evaluator(), load=_io.load, save=_io.save,
                              transform=lambda x, kind: (x, np.ones(x.shape[:-1])),
                              seeds=seeds, metric_chunks=metric, gu=SimpleNamespace(cross=cross),
                              BQ=np.eye(3), WQ=np.full(3, 1./3),
                              BQ8=np.full((1, 3), 1./3), WQ8=np.ones(1))
    path = tmp_path/'flux.npz'
    fans = np.array([[[.5, .1], [.52, .12], [.47, .16]],
                     [[.7, .2], [.74, .22], [.66, .25]]])
    original = _wall_fan_fluxes(context, path, fans, .25)
    extrema = vars(context.evaluator).copy()
    assert calls == [6, 2]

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
    np.testing.assert_array_equal(reordered, original[:, ::-1])
    assert calls == [6, 2]
    calls.clear()
    _wall_fan_fluxes(context, path, fans[::-1], .5)
    context.WQ8 = np.array([.5])
    _wall_fan_fluxes(context, path, fans[::-1], .5)
    assert calls == [6, 2, 6, 2]
    calls.clear()
    assert _wall_fan_fluxes(context, path, fans[:0], .5).shape == (2, 0)
    assert not calls
