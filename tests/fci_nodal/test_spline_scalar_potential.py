import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

from drbx.fci_nodal.evaluators.spline_scalar_potential import JaxSplinePotential


def make_spline(scale=1.0):
    cells, degree = 8, 3
    r, toroidal, z = np.ogrid[:cells + degree, :cells, :cells + degree]
    coefficients = 0.002 * (1 + r / cells) * (1 + z / cells) * np.sin(2 * np.pi * toroidal / cells)
    return JaxSplinePotential(
        scale * coefficients,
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


def test_solve_phi_supports_reverse_mode_differentiation():
    def solve(r, z, eta, start, scale):
        return make_spline(scale).solve_phi(r, z, eta, start)

    spline = make_spline()
    r, z, eta, start = 1.0, 0.0, 0.2, 0.1
    phi, derivative = jax.value_and_grad(solve, argnums=(0, 1, 2, 3, 4))(r, z, eta, start, 1.0)
    recovered, eta_r, eta_phi, eta_z = spline.eta_and_partials(r, phi, z)
    eta_scale = spline.value(r, phi, z) / spline.G
    np.testing.assert_allclose(recovered, eta, rtol=0, atol=1e-12)
    expected = np.array([-eta_r, -eta_z, 1.0, 0.0, -eta_scale]) / eta_phi
    np.testing.assert_allclose(derivative, expected, rtol=1e-12, atol=1e-12)

    def phi_of_eta(e):
        return solve(r, z, e, start, 1.0)

    eta_phiphi = jax.grad(lambda p: spline.eta_and_partials(r, p, z)[2])(phi)
    np.testing.assert_allclose(jax.jacfwd(jax.jacfwd(phi_of_eta))(eta),
                               -eta_phiphi / eta_phi**3, rtol=1e-12, atol=1e-12)


def test_solve_phi_accepts_replicated_start_with_sharded_points():
    devices = jax.local_devices(backend="cpu")
    if len(devices) < 2:
        pytest.skip("requires two CPU devices")
    mesh = Mesh(np.asarray(devices[:2]), ("points",))
    spline = make_spline()

    def solve(eta, start):
        return spline.solve_phi(1.0, 0.0, eta, start)

    sharded = jax.jit(jax.shard_map(solve, mesh=mesh, in_specs=(P("points"), P()), out_specs=P("points")))
    eta = jnp.array([0.2, 0.35, 0.6, 0.75], dtype=jnp.float64)
    start = jnp.asarray(0.1, dtype=jnp.float64)
    phi, tangent = jax.jvp(sharded, (eta, start), (jnp.ones_like(eta), jnp.ones_like(start)))
    eta_at_solution, _, eta_phi, _ = spline.eta_and_partials(1.0, phi, 0.0)
    np.testing.assert_allclose(eta_at_solution, eta, rtol=0, atol=1e-12)
    np.testing.assert_allclose(tangent, 1.0 / eta_phi, rtol=1e-12, atol=1e-12)
