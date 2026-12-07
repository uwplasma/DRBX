import jax
import numpy as np

from drbx.fci_nodal.evaluators.spline_scalar_potential import JaxSplinePotential


def test_solve_phi_supports_reverse_mode_differentiation():
    cells, degree = 8, 3
    spline = JaxSplinePotential(
        np.zeros((cells + degree, cells, cells + degree)),
        G=0.5,
        R_lo=0.5,
        h_R=0.125,
        Z_lo=-0.5,
        h_Z=0.125,
        phi0=0.0,
        period=1.0,
        degree=degree,
        nR=cells,
        nZ=cells,
        nphi=cells,
    )

    def solve(eta):
        return spline.solve_phi(1.0, 0.0, eta, 0.1)

    # With zero spline coefficients and phi0 = 0, the root is phi = eta.
    phi, derivative = jax.value_and_grad(solve)(0.2)
    np.testing.assert_allclose([phi, derivative], [0.2, 1.0], rtol=0, atol=1e-12)
