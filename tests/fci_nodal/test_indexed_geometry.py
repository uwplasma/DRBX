"""Canonical source ordering and weighted cylindrical face quadrature."""
import numpy as np
import pytest

from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec
from drbx.fci_nodal.geometry_build.indexed import IndexedGeometry
from drbx.fci_nodal.geometry_build.numerics import face_quadrature
from drbx.fci_nodal.geometry_build.options import GeometryOptions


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
    records = np.zeros((2, 9))
    records[:, 2:4] = [[0, .5], [-.75, 0]]
    def field(q):
        A = np.broadcast_to(np.diag([2., 3., 4.]), (len(q), 3, 3))
        B = np.broadcast_to([1., 0., -2.], (len(q), 3))
        return B, np.full(len(q), 4.), A, q
    q, mu = face_quadrature(dict(HOP=.25), field, 2, dict(records=records, areas=np.array([3., 2.])))
    np.testing.assert_allclose(q, [[.5, np.pi/2, .75], [.75, np.pi, .75]])
    np.testing.assert_allclose(mu, [72., 32.])
