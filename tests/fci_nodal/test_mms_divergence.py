"""Conservative parallel MMS sources on a non-solenoidal fitted field."""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec, EtaFilterTable
from drbx.fci_nodal.evaluators.magnetic_field import Evaluator
from drbx.fci_nodal.mms.evolved import parallel_continuum
from drbx.fci_nodal.mms.prepare import _parallel_geometry
from tests.fci_nodal.support.backend import enable_x64


class StretchedSlab(NamedTuple):
    scale: float

    def position_and_jacobian(self, q):
        scales = jnp.array([self.scale, 1., 1.])
        return q * scales, jnp.broadcast_to(jnp.diag(scales), (len(q), 3, 3))


def test_mms_parallel_geometry_keeps_fitted_field_divergence():
    # Physical B = (x, 1, 0), x = 2u. The table stores J B^i = (2u, 2, 0).
    # div B = 1, div b = (1 + x^2)^(-3/2), neither is zero.
    with enable_x64():
        spec = EtaFilterSpec(max_harmonic_per_period=0)
        values = np.zeros((5, 4, 1, 3))
        values[:, :, 0, 0] = 2 * np.linspace(0, 1, 5)[:, None]
        values[:, :, 0, 1] = 2
        table = EtaFilterTable(values, spec, 1.).to_jax()
        evaluator = Evaluator(StretchedSlab(2.), table, spec)
        points = np.array([[.15, .2, .4], [.5, .6, .8], [.91, 1., 2.]])
        geom = _parallel_geometry(evaluator, points, points[:1])
        x = 2 * points[:, 0]
        magnitude = np.hypot(x, 1.)
        np.testing.assert_allclose(geom["divb"], magnitude**-3, atol=1e-13)
        np.testing.assert_allclose(geom["hit_b"], geom["b"][:1], atol=1e-13)

        # Diffusion of f = x^2: d/dx (2 x^3 / (1 + x^2)).
        lap = 8 * geom["b"][:, 0]**2 + 4 * x * geom["c"][:, 0]
        np.testing.assert_allclose(lap, 2 * x**2 * (3 + x**2) / magnitude**4, atol=1e-13)

        # Constant physical state isolates divergence of n Ve, Vi, Ve and j.
        state = jnp.tile(jnp.array([2., 3., 4., 5., 2., 1.]), (len(x), 1))
        rhs = parallel_continuum(state, jnp.zeros_like(state), 0., geom["divb"], magnitude, 1., 1836.)
        expected = np.tile([-4., .71*6-4, (4/3)*(6-10), 0., 0., 3.], (len(x), 1))
        expected[:, 5] *= magnitude**2
        np.testing.assert_allclose(rhs, expected / magnitude[:, None]**3, atol=1e-13)
