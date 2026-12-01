"""Check that fine polygon hand-out preserves canonical results."""
import numpy as np

from drbx.fci_nodal.operator_build.parallel import _polygon_kernels as polygon
from drbx.fci_nodal.operator_build.parallel._rays import trace_pool
from drbx.fci_nodal.options import PolygonBuildOptions


def test_polygon_children_keep_triangle_moments_and_overlap_order():
    options = PolygonBuildOptions()
    shared = polygon.bind(options, None)
    tiles = shared.arc_tiles()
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
                    for owners, poly in shared.intersections(xy, p['maps'][i], c, tiles):
                        area, bary, point = shared.moment(xy, poly, 'half')
                        expected.append((i, owners, area, bary, polygon.seeds(point[None], .5)[0], poly))
            for row, ref in zip(actual, expected, strict=True):
                assert row[:2] == ref[:2]
                for value, target in zip(row[2:], ref[2:], strict=True):
                    assert np.asarray(value).tobytes() == np.asarray(target).tobytes()
        chunks = polygon.triangle_chunks(pool, options, 2, 0, np.flatnonzero(selected), p, None)
        actual = [row for _, rows in chunks for row in rows]
        expected = shared.overlaps(p, 0, tiles, selected)
        for row, ref in zip(actual, expected, strict=True):
            assert row[:2] == ref[:2]
            for value, target in zip(row[2:], ref[2:], strict=True):
                assert np.asarray(value).tobytes() == np.asarray(target).tobytes()
