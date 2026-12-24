from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import jax
import pytest

from drbx.geometry import MetricTensor3D, build_metric_report, build_synthetic_stellarator_geometry, identity_fci_maps
from drbx.native.fci import (
    conservative_parallel_diffusion_fci,
    conservative_perp_diffusion_xz,
    fci_yup,
    grad_parallel_fci,
    logical_exb_bracket_xz,
    metric_weighted_scalar_laplacian_3d,
)
from drbx.native.fci_sheath_recycling import compute_fci_sheath_recycling
from drbx.native.fci_drb_rhs import FciDrbRhsParameters, FciDrbState, compute_fci_drb_rhs
from drbx.native.fci_vorticity import (
    _vorticity_conductances,
    _vorticity_diagonal,
    apply_fci_vorticity_operator,
    solve_fci_vorticity_potential_cg,
)


def test_synthetic_stellarator_geometry_metric_and_maps_are_valid() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=10, ny=8, nz=16)

    report = build_metric_report(geometry.metric)

    assert report["passed"] is True
    assert geometry.maps.shape == (10, 8, 16)
    assert float(jnp.max(geometry.metric.Bxy)) > float(jnp.min(geometry.metric.Bxy))
    assert float(jnp.min(geometry.connection_length)) > 0.0


def test_identity_fci_maps_reproduce_neighboring_plane_values() -> None:
    maps = identity_fci_maps(nx=4, ny=5, nz=6, dphi=0.2)
    field = jnp.arange(4 * 5 * 6, dtype=jnp.float64).reshape((4, 5, 6))

    actual = fci_yup(field, maps)
    expected = jnp.roll(field, -1, axis=1)

    assert jnp.allclose(actual, expected)
    assert jnp.allclose(grad_parallel_fci(jnp.ones_like(field), maps), 0.0)


def test_fci_sheath_recycling_closes_particle_and_current_balance() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=10, ny=8, nz=16)
    density = 1.0 + 0.1 * geometry.radial
    electron_temperature = 0.1 + 0.02 * geometry.radial
    ion_temperature = 0.08 + 0.01 * geometry.radial

    result = compute_fci_sheath_recycling(
        density,
        electron_temperature,
        ion_temperature,
        geometry.maps,
        recycling_fraction=0.95,
    )

    assert float(result.total_ion_particle_loss) > 0.0
    assert float(jnp.abs(result.particle_recycling_residual)) < 1.0e-12
    assert float(jnp.abs(result.current_balance_residual)) < 1.0e-12
    assert float(jnp.max(result.target_heat_load)) > 0.0


def test_conservative_fci_diffusion_annihilates_constants_and_dissipates() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=10, ny=8, nz=16)
    coefficient = jnp.ones(geometry.shape, dtype=jnp.float64) * 0.07
    constant = jnp.ones(geometry.shape, dtype=jnp.float64)
    field = jnp.sin(jnp.pi * geometry.radial) * jnp.cos(2.0 * geometry.poloidal_angle - 5.0 * geometry.toroidal_angle)

    parallel_constant = conservative_parallel_diffusion_fci(
        constant,
        coefficient,
        geometry.maps,
        jacobian=geometry.metric.J,
    )
    perpendicular_constant = conservative_perp_diffusion_xz(constant, coefficient, geometry.metric)
    parallel_energy_rate = jnp.mean(field * conservative_parallel_diffusion_fci(field, coefficient, geometry.maps, jacobian=geometry.metric.J))
    perpendicular_energy_rate = jnp.mean(field * conservative_perp_diffusion_xz(field, coefficient, geometry.metric))

    assert float(jnp.max(jnp.abs(parallel_constant))) < 1.0e-12
    assert float(jnp.max(jnp.abs(perpendicular_constant))) < 1.0e-12
    assert float(parallel_energy_rate) < 0.0
    assert float(perpendicular_energy_rate) < 0.0


def _cross_metric_case(n: int, stretch: float = 0.0):
    # Oblique mode with zero total radial flux g11 u_x + g13 u_z on both walls.
    g13 = 0.25
    coefficients = lambda x, z: (1.0 + 0.2 * jnp.cos(z), 1.0 + 0.1 * jnp.sin(z), 1.2 + 0.1 * jnp.cos(z))  # noqa: E731
    exact = lambda x, z: jnp.cos(jnp.pi * x) * jnp.cos(2.0 * (z - g13 * x))  # noqa: E731

    def full_operator(x, z):
        def flux(x, z):
            jac, coef, g33 = coefficients(x, z)
            ux, uz = jax.grad(exact, (0, 1))(x, z)
            return jac * coef * (ux + g13 * uz), jac * coef * (g13 * ux + g33 * uz)

        divergence = jax.grad(lambda a: flux(a, z)[0])(x) + jax.grad(lambda b: flux(x, b)[1])(z)
        return divergence / coefficients(x, z)[0]

    # Cell centres are midpoints of the mapped edges s + stretch sin(2 pi s)/(2 pi).
    def cells(count, length):
        s = jnp.arange(count + 1) / count
        edges = length * (s + stretch * jnp.sin(2.0 * jnp.pi * s) / (2.0 * jnp.pi))
        return 0.5 * (edges[1:] + edges[:-1]), jnp.diff(edges)

    (x, dx), (z, dz) = cells(n, 1.0), cells(2 * n, 2.0 * jnp.pi)
    X, Z = (value[:, None, :] for value in jnp.meshgrid(x, z, indexing="ij"))
    DX, DZ = (value[:, None, :] for value in jnp.meshgrid(dx, dz, indexing="ij"))
    jac, coef, g33 = coefficients(X, Z)
    ones = jnp.ones_like(X)
    metric = _xz_metric(jac, ones, g33, g13 * ones, dx=DX, dz=DZ)
    source = jax.vmap(jax.vmap(jax.vmap(full_operator)))(X, Z)
    return exact(X, Z), coef, metric, source


def test_perp_diffusion_cross_metric_term_converges_at_second_order() -> None:
    solution_errors = {False: [], True: []}
    for n in (8, 16):
        field, coef, metric, source = _cross_metric_case(n)
        shape = field.shape
        for cross in (False, True):
            matrix = np.asarray(
                jax.jacfwd(lambda v: conservative_perp_diffusion_xz(v.reshape(shape), coef, metric, cross_term=cross).ravel())(
                    jnp.zeros(field.size)
                )
            )
            weights = np.asarray(metric.J * metric.dx * metric.dz).ravel()
            weighted = weights[:, None] * matrix
            assert np.max(np.abs(weighted - weighted.T)) < 1.0e-12 * np.max(np.abs(weighted))
            assert np.linalg.eigvalsh(-weighted)[1] > 0.0
            bordered = np.block([[matrix, weights[:, None] / weights.sum()], [weights[None, :], np.zeros((1, 1))]])
            solution = np.linalg.solve(bordered, np.append(np.asarray(source).ravel(), 0.0))[:-1]
            reference = np.asarray(field).ravel()
            reference = reference - np.sum(weights * reference) / weights.sum()
            solution_errors[cross].append(
                np.sqrt(np.sum(weights * (solution - reference) ** 2) / np.sum(weights * reference**2))
            )

    assert np.log2(solution_errors[True][0] / solution_errors[True][1]) > 1.9
    assert solution_errors[True][1] < 0.02
    assert min(solution_errors[False]) > 0.25

    interior_errors = []
    for n in (16, 32):
        field, coef, metric, source = _cross_metric_case(n)
        error = conservative_perp_diffusion_xz(field, coef, metric, cross_term=True) - source
        interior_errors.append(float(jnp.sqrt(jnp.sum((metric.J * error**2)[1:-1]) / jnp.sum((metric.J * source**2)[1:-1]))))
        unchanged = conservative_perp_diffusion_xz(field, coef, metric)
        no_cross = dataclasses.replace(metric, g13=jnp.zeros_like(metric.g13))
        assert bool(jnp.all(unchanged == conservative_perp_diffusion_xz(field, coef, no_cross)))
        assert bool(jnp.all(unchanged == conservative_perp_diffusion_xz(field, coef, no_cross, cross_term=True)))
    assert np.log2(interior_errors[0] / interior_errors[1]) > 1.9


def _xz_metric(jac, g11, g33, g13, *, dx=None, dz=None):
    ones, zeros = jnp.ones_like(jac), jnp.zeros_like(jac)
    return MetricTensor3D(
        dx=ones if dx is None else dx, dy=ones, dz=ones if dz is None else dz, J=jac, Bxy=ones,
        g11=g11, g22=ones, g33=g33, g12=zeros, g13=g13, g23=zeros,
        g_11=ones, g_22=ones, g_33=ones, g_12=zeros, g_13=zeros, g_23=zeros,
    )


def test_perp_diffusion_cross_metric_term_dissipates_with_jumps_in_k() -> None:
    def weighted_matrix(coef, metric):
        shape = coef.shape
        matrix = jax.jacfwd(lambda v: conservative_perp_diffusion_xz(v.reshape(shape), coef, metric, cross_term=True).ravel())(
            jnp.zeros(coef.size)
        )
        return np.asarray(metric.J).ravel()[:, None] * np.asarray(matrix)

    ones = jnp.ones((5, 1, 5))
    coef = ones.at[1, 0, 1].set(100.0)
    field = np.zeros(25)
    field[12] = 1.0
    weighted = weighted_matrix(coef, _xz_metric(ones, ones, ones, -0.5 * ones))
    assert field @ weighted @ field < 0.0
    assert np.linalg.eigvalsh(weighted)[-1] < 1.0e-12

    rng = np.random.default_rng(13)
    for _ in range(6):
        jac, g11, g33 = (jnp.asarray(rng.uniform(0.5, 2.0, (6, 1, 7))) for _ in range(3))
        coef = jnp.asarray(10.0 ** rng.uniform(-3.0, 3.0, (6, 1, 7)))
        nu = jnp.asarray(rng.uniform(-0.95, 0.95, (6, 1, 7)))
        weighted = weighted_matrix(coef, _xz_metric(jac, g11, g33, nu * jnp.sqrt(g11 * g33)))
        assert np.max(np.abs(weighted - weighted.T)) < 1.0e-12 * np.max(np.abs(weighted))
        assert np.linalg.eigvalsh(-weighted)[0] > -1.0e-10 * np.max(np.abs(weighted))


def test_cross_metric_operators_are_symmetric_and_dissipative_on_stretched_cells() -> None:
    rng = np.random.default_rng(17)
    shape = (6, 1, 7)
    dx = jnp.asarray(np.broadcast_to(0.1 * 1.3 ** np.arange(6)[:, None, None], shape))
    dz = jnp.asarray(np.broadcast_to(0.2 * 1.3 ** np.arange(7), shape))
    for case in range(8):
        jac, g11, g33 = (jnp.asarray(rng.uniform(0.5, 2.0, shape)) for _ in range(3))
        nu = 0.95 * jnp.asarray(rng.choice([-1.0, 1.0], shape) if case % 2 else rng.uniform(-1.0, 1.0, shape))
        metric = _xz_metric(jac, g11, g33, nu * jnp.sqrt(g11 * g33), dx=dx, dz=dz)
        coef = jnp.asarray(10.0 ** rng.uniform(-3.0, 3.0, shape))
        for operator in (
            lambda v: -conservative_perp_diffusion_xz(v, coef, metric, cross_term=True),
            lambda v: apply_fci_vorticity_operator(v, coef, metric, boussinesq=False, regularization=0.0, cross_term=True),
        ):
            matrix = np.asarray(jax.jacfwd(lambda v: operator(v.reshape(shape)).ravel())(jnp.zeros(jac.size)))
            weighted = np.asarray(jac * dx * dz).ravel()[:, None] * matrix
            scale = np.max(np.abs(weighted))
            assert np.max(np.abs(weighted - weighted.T)) < 1.0e-13 * scale
            assert np.linalg.eigvalsh(weighted)[0] > -1.0e-13 * scale


def test_zero_wall_flux_reduces_the_z_diffusivity_of_a_single_row() -> None:
    # Zero radial flux at both walls of one row gives f_x = -(g13 / g11) f_z, so the z flux is K (g33 - g13^2 / g11) f_z.
    g11, g33, g13, k = 1.3, 1.7, 0.9, 2.0
    ones = jnp.ones((1, 1, 8))
    metric = _xz_metric(ones, g11 * ones, g33 * ones, g13 * ones)
    field = jnp.asarray(np.random.default_rng(3).normal(size=ones.shape))
    second_difference = jnp.roll(field, -1, axis=2) - 2.0 * field + jnp.roll(field, 1, axis=2)
    result = conservative_perp_diffusion_xz(field, k * ones, metric, cross_term=True)
    np.testing.assert_allclose(result, k * (g33 - g13**2 / g11) * second_difference, rtol=1.0e-12, atol=1.0e-13)


def test_perp_diffusion_cross_metric_term_gradient_is_finite_at_zero_k() -> None:
    ones = jnp.ones((4, 1, 5))
    coef = ones.at[1:3, :, 2:4].set(0.0)
    field = jnp.asarray(np.random.default_rng(3).normal(size=coef.shape))
    metric = _xz_metric(ones, ones, ones, 0.5 * ones)
    grad = jax.grad(lambda k: jnp.sum(field * conservative_perp_diffusion_xz(field, k, metric, cross_term=True)))(coef)
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_vorticity_cg_applies_the_cross_metric_operator() -> None:
    rng = np.random.default_rng(5)
    jac, g11, g33 = (jnp.asarray(rng.uniform(0.5, 2.0, (6, 1, 7))) for _ in range(3))
    metric = _xz_metric(jac, g11, g33, jnp.asarray(rng.uniform(-0.9, 0.9, jac.shape)) * jnp.sqrt(g11 * g33))
    density = jnp.asarray(10.0 ** rng.uniform(-2.0, 2.0, jac.shape))
    options = dict(boussinesq=False, regularization=0.0, cross_term=True)
    apply = lambda v: apply_fci_vorticity_operator(v.reshape(jac.shape), density, metric, **options)  # noqa: E731
    weighted = np.asarray(jac).ravel()[:, None] * np.asarray(jax.jacfwd(lambda v: apply(v).ravel())(jnp.zeros(jac.size)))
    scale = np.max(np.abs(weighted))
    assert np.max(np.abs(weighted - weighted.T)) < 1.0e-14 * scale
    eigenvalues = np.linalg.eigvalsh(weighted)
    assert eigenvalues[0] > -1.0e-14 * scale and eigenvalues[1] > 1.0e-4 * scale

    rhs = jnp.asarray(rng.normal(size=jac.shape))
    result = solve_fci_vorticity_potential_cg(rhs, density, metric, iterations=3, preconditioner="jacobi", **options)
    rhs = rhs - jnp.sum(jac * rhs) / jnp.sum(jac)
    assert float(jnp.max(jnp.abs(result.residual - rhs + apply(result.potential)))) < 1.0e-13 * float(jnp.max(jnp.abs(rhs)))


def test_vorticity_jacobi_diagonal_matches_cross_metric_operator() -> None:
    rng = np.random.default_rng(11)
    shape = (6, 1, 7)
    ones = jnp.ones(shape)
    for varying in (False, True):
        jac, g11, g33 = (jnp.asarray(rng.uniform(0.5, 2.0, shape)) for _ in range(3))
        dx, dz = (ones * jnp.asarray(rng.uniform(0.2, 1.0, s)) if varying else 0.4 * ones for s in ((6, 1, 1), (1, 1, 7)))
        g13 = 0.9 * jnp.sqrt(g11 * g33) * jnp.asarray(rng.choice([-1.0, 1.0], shape))
        metric = _xz_metric(jac, g11, g33, g13, dx=dx, dz=dz)
        density = jnp.asarray(10.0 ** rng.uniform(-2.0, 2.0, shape))
        for cross in (False, True):
            column = lambda v: -conservative_perp_diffusion_xz(v.reshape(shape), density, metric, cross_term=cross).ravel()  # noqa: E731
            dense = np.diag(np.asarray(jax.jacfwd(column)(jnp.zeros(jac.size)))).reshape(shape)
            conductances = _vorticity_conductances(density, metric, boussinesq=False, cross_term=cross)
            diagonal = np.asarray(_vorticity_diagonal(*conductances[2:]))
            error = np.abs(diagonal / dense - 1.0)
            assert np.max(error[[0, -1]]) < 1.0e-12 and np.max(error[1:-1]) < 1.0e-12


@pytest.mark.parametrize("stretch", [0.0, 0.3])
def test_vorticity_cg_cross_metric_solution_converges_at_second_order(stretch) -> None:
    errors = {False: [], True: []}
    for n in (8, 16):
        field, coef, metric, source = _cross_metric_case(n, stretch)
        volume = metric.J * metric.dx * metric.dz
        reference = field - jnp.sum(volume * field) / jnp.sum(volume)
        for cross in (False, True):
            potential = solve_fci_vorticity_potential_cg(
                -source, coef, metric, iterations=300, boussinesq=False, regularization=0.0,
                preconditioner="jacobi", cross_term=cross,
            ).potential
            errors[cross].append(float(jnp.sqrt(jnp.sum(volume * (potential - reference) ** 2) / jnp.sum(volume * reference**2))))
    assert np.log2(errors[True][0] / errors[True][1]) > 1.9
    assert errors[True][1] < (0.015 if stretch else 0.012)
    assert min(errors[False]) > 0.25


def test_vorticity_jacobi_cg_converges_within_120_iterations_with_cross_metric_term() -> None:
    # On this plane Jacobi CG reaches 1e-8 in about 106 iterations without g13 and 112 with it.
    geometry = build_synthetic_stellarator_geometry(nx=10, ny=8, nz=18)
    phi = jnp.sin(2.0 * geometry.poloidal_angle - 3.0 * geometry.toroidal_angle) + 0.35 * geometry.radial
    density = 1.0 + 0.2 * geometry.radial + 0.06 * jnp.cos(geometry.poloidal_angle - 2.0 * geometry.toroidal_angle)
    residuals = {}
    for cross in (False, True):
        vorticity = apply_fci_vorticity_operator(phi, density, geometry.metric, boussinesq=False, cross_term=cross)
        for preconditioner in (None, "jacobi"):
            residuals[cross, preconditioner] = float(solve_fci_vorticity_potential_cg(
                vorticity, density, geometry.metric, iterations=120, boussinesq=False,
                preconditioner=preconditioner, cross_term=cross,
            ).residual_l2)
    assert residuals[True, "jacobi"] < 1.0e-8 and residuals[False, "jacobi"] < 1.0e-8
    assert residuals[True, None] > 1.0e3 * residuals[True, "jacobi"]


def test_cross_metric_stencil_float32_zero_diffusivity_has_finite_gradients() -> None:
    from drbx.native.fci import _cross_metric_stencil

    shape = (4, 1, 5)
    dx = jnp.full(shape, 0.25, dtype=jnp.float32)
    dz = jnp.full(shape, 0.5, dtype=jnp.float32)
    dx_face = 0.5 * (dx[1:] + dx[:-1])
    dz_plus = 0.5 * (dz + jnp.roll(dz, -1, axis=2))

    def loss(coef: jnp.ndarray) -> jnp.ndarray:
        kx = coef
        kz = coef
        kxz = 0.5 * coef
        kx_face = 0.5 * (kx[1:] + kx[:-1])
        kz_face = 0.5 * (kz + jnp.roll(kz, -1, axis=2))
        w, wall = _cross_metric_stencil(kxz, kx, kx_face, kz_face, dx, dz, dx_face, dz_plus)
        return jnp.sum(w) + jnp.sum(wall)

    zero_coef = jnp.zeros(shape, dtype=jnp.float32)
    val, grad = jax.value_and_grad(loss)(zero_coef)
    assert val.dtype == jnp.float32 and grad.dtype == jnp.float32
    assert bool(jnp.isfinite(val))
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_metric_weighted_scalar_laplacian_3d_matches_cartesian_mms() -> None:
    errors = []
    resolutions = np.asarray([12, 16, 24], dtype=np.int64)
    for resolution in resolutions:
        metric = _identity_metric_3d(nx=resolution, ny=resolution, nz=2 * resolution)
        x = jnp.arange(resolution, dtype=jnp.float64) / float(resolution)
        y = 2.0 * jnp.pi * jnp.arange(resolution, dtype=jnp.float64) / float(resolution)
        z = 2.0 * jnp.pi * jnp.arange(2 * resolution, dtype=jnp.float64) / float(2 * resolution)
        X, Y, Z = jnp.meshgrid(x, y, z, indexing="ij")
        field = jnp.sin(2.0 * jnp.pi * X) * jnp.cos(3.0 * Y) * jnp.sin(2.0 * Z)
        exact = -((2.0 * jnp.pi) ** 2 + 3.0**2 + 2.0**2) * field

        actual = metric_weighted_scalar_laplacian_3d(
            field,
            metric,
            periodic_axes=(True, True, True),
        )
        errors.append(float(jnp.sqrt(jnp.mean(jnp.square(actual - exact)))))

    slope, _ = np.polyfit(np.log(1.0 / resolutions.astype(np.float64)), np.log(np.asarray(errors)), 1)
    assert float(slope) > 1.7
    assert errors[-1] < 0.35 * errors[0]


def test_logical_exb_bracket_xz_matches_periodic_cartesian_mms() -> None:
    errors = []
    resolutions = np.asarray([16, 24, 32], dtype=np.int64)
    for resolution in resolutions:
        metric = _identity_metric_3d(nx=resolution, ny=4, nz=2 * resolution)
        x = jnp.arange(resolution, dtype=jnp.float64) / float(resolution)
        y = jnp.arange(4, dtype=jnp.float64)
        z = 2.0 * jnp.pi * jnp.arange(2 * resolution, dtype=jnp.float64) / float(2 * resolution)
        X, _, Z = jnp.meshgrid(x, y, z, indexing="ij")
        phi = jnp.sin(2.0 * jnp.pi * X) * jnp.cos(Z)
        field = jnp.cos(2.0 * jnp.pi * X) * jnp.sin(2.0 * Z)
        exact = (
            2.0 * jnp.pi * jnp.square(jnp.sin(2.0 * jnp.pi * X)) * jnp.sin(Z) * jnp.sin(2.0 * Z)
            - 4.0 * jnp.pi * jnp.square(jnp.cos(2.0 * jnp.pi * X)) * jnp.cos(Z) * jnp.cos(2.0 * Z)
        )

        actual = logical_exb_bracket_xz(phi, field, metric, periodic_x=True, periodic_z=True)
        errors.append(float(jnp.sqrt(jnp.mean(jnp.square(actual - exact)))))

        assert float(jnp.abs(jnp.mean(actual))) < 1.0e-12
        assert (
            float(
                jnp.max(
                    jnp.abs(
                        logical_exb_bracket_xz(
                            phi,
                            jnp.ones_like(field),
                            metric,
                            periodic_x=True,
                            periodic_z=True,
                        )
                    )
                )
            )
            < 1.0e-12
        )

    slope, _ = np.polyfit(np.log(1.0 / resolutions.astype(np.float64)), np.log(np.asarray(errors)), 1)
    assert float(slope) > 1.6
    assert errors[-1] < 0.45 * errors[0]


def test_fci_drb_pytree_rhs_is_jvp_transformable() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=6, ny=5, nz=10)
    radial = geometry.radial
    theta = geometry.poloidal_angle
    phi = geometry.toroidal_angle
    state = FciDrbState(
        ion_density=1.0 + 0.15 * radial,
        electron_density=1.0 + 0.15 * radial,
        neutral_density=0.2 + 0.1 * radial,
        ion_pressure=0.08 + 0.02 * radial,
        electron_pressure=0.10 + 0.03 * radial,
        neutral_pressure=0.01 + 0.003 * radial,
        ion_momentum=0.02 * jnp.cos(2.0 * theta - 5.0 * phi),
        neutral_momentum=0.01 * jnp.sin(theta - 5.0 * phi),
        vorticity=0.04 * jnp.sin(2.0 * theta - 5.0 * phi),
    )
    tangent = jax.tree_util.tree_map(lambda value: jnp.ones_like(value) * 1.0e-3, state)

    def objective(candidate: FciDrbState) -> jnp.ndarray:
        result = compute_fci_drb_rhs(
            candidate,
            maps=geometry.maps,
            metric=geometry.metric,
            parameters=FciDrbRhsParameters(potential_iterations=8),
        )
        return jnp.sum(result.rhs.ion_density) + jnp.sum(result.rhs.neutral_density) + result.potential_residual_l2

    value, derivative = jax.jvp(objective, (state,), (tangent,))

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(derivative))


def test_fci_drb_rhs_potential_boussinesq_switch_changes_potential_only() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=6, ny=5, nz=10)
    radial = geometry.radial
    theta = geometry.poloidal_angle
    phi = geometry.toroidal_angle
    state = FciDrbState(
        ion_density=1.0 + 0.35 * radial + 0.08 * jnp.cos(theta - 2.0 * phi),
        electron_density=1.0 + 0.35 * radial + 0.08 * jnp.cos(theta - 2.0 * phi),
        neutral_density=0.2 + 0.1 * radial,
        ion_pressure=0.08 + 0.02 * radial,
        electron_pressure=0.10 + 0.03 * radial,
        neutral_pressure=0.01 + 0.003 * radial,
        ion_momentum=0.02 * jnp.cos(2.0 * theta - 5.0 * phi),
        neutral_momentum=0.01 * jnp.sin(theta - 5.0 * phi),
        vorticity=0.04 * jnp.sin(2.0 * theta - 5.0 * phi),
    )
    boussinesq = compute_fci_drb_rhs(
        state,
        maps=geometry.maps,
        metric=geometry.metric,
        parameters=FciDrbRhsParameters(
            potential_iterations=10,
            potential_boussinesq=True,
        ),
    )
    non_boussinesq = compute_fci_drb_rhs(
        state,
        maps=geometry.maps,
        metric=geometry.metric,
        parameters=FciDrbRhsParameters(
            potential_iterations=10,
            potential_boussinesq=False,
        ),
    )
    potential_relative_difference = jnp.linalg.norm(
        non_boussinesq.potential - boussinesq.potential
    ) / jnp.maximum(jnp.linalg.norm(boussinesq.potential), 1.0e-30)
    rhs_difference = max(
        float(jnp.max(jnp.abs(left - right)))
        for left, right in zip(
            jax.tree_util.tree_leaves(boussinesq.rhs),
            jax.tree_util.tree_leaves(non_boussinesq.rhs),
            strict=True,
        )
    )

    assert float(potential_relative_difference) > 1.0e-4
    assert rhs_difference < 1.0e-12


def test_fci_drb_rhs_cross_term_switch_reaches_all_perpendicular_operators() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=6, ny=5, nz=10)
    metric = geometry.metric
    wave = 1.0 + 0.3 * geometry.radial * jnp.cos(2.0 * geometry.poloidal_angle - geometry.toroidal_angle)
    state = FciDrbState(**{field.name: wave for field in dataclasses.fields(FciDrbState)})
    off, default, on = (
        compute_fci_drb_rhs(state, maps=geometry.maps, metric=metric, parameters=FciDrbRhsParameters(**options))
        for options in ({"perp_cross_term": False}, {}, {"perp_cross_term": True})
    )
    for left, right in zip(jax.tree_util.tree_leaves(off.rhs), jax.tree_util.tree_leaves(default.rhs), strict=True):
        assert bool(jnp.all(left == right))

    def change(coefficient):
        plain, full = (conservative_perp_diffusion_xz(wave, coefficient, metric, cross_term=cross) for cross in (False, True))
        return full - plain

    ones = jnp.ones_like(wave)
    for name, coefficient in (("vorticity", 2.0e-4), ("neutral_density", 4.0e-4), ("neutral_pressure", 4.0e-4)):
        expected = change(coefficient * ones)
        assert float(jnp.max(jnp.abs(expected))) > 1.0e-6
        np.testing.assert_allclose(getattr(on.rhs, name) - getattr(off.rhs, name), expected, rtol=0.0, atol=1.0e-13)
    potential = solve_fci_vorticity_potential_cg(wave, wave, metric, iterations=40, cross_term=True).potential
    np.testing.assert_allclose(on.potential, potential, rtol=1.0e-12)
    assert float(jnp.linalg.norm(on.potential - off.potential)) > 1.0e-3 * float(jnp.linalg.norm(off.potential))


def test_fci_drb_rhs_potential_feedback_changes_plasma_rhs_and_is_jvp_safe() -> None:
    geometry = build_synthetic_stellarator_geometry(nx=6, ny=5, nz=10)
    radial = geometry.radial
    theta = geometry.poloidal_angle
    phi = geometry.toroidal_angle
    state = FciDrbState(
        ion_density=1.0 + 0.35 * radial + 0.08 * jnp.cos(theta - 2.0 * phi),
        electron_density=1.0 + 0.32 * radial + 0.06 * jnp.sin(theta + phi),
        neutral_density=0.2 + 0.1 * radial,
        ion_pressure=(0.08 + 0.02 * radial) * (1.0 + 0.04 * jnp.cos(2.0 * theta)),
        electron_pressure=(0.10 + 0.03 * radial) * (1.0 + 0.03 * jnp.sin(theta - phi)),
        neutral_pressure=0.01 + 0.003 * radial,
        ion_momentum=0.02 * jnp.cos(2.0 * theta - 5.0 * phi),
        neutral_momentum=0.01 * jnp.sin(theta - 5.0 * phi),
        vorticity=0.04 * jnp.sin(2.0 * theta - 5.0 * phi) + 0.01 * jnp.cos(theta + phi),
    )
    common = {
        "potential_iterations": 10,
        "plasma_exb_advection_strength": 0.04,
    }
    boussinesq = compute_fci_drb_rhs(
        state,
        maps=geometry.maps,
        metric=geometry.metric,
        parameters=FciDrbRhsParameters(potential_boussinesq=True, **common),
    )
    non_boussinesq = compute_fci_drb_rhs(
        state,
        maps=geometry.maps,
        metric=geometry.metric,
        parameters=FciDrbRhsParameters(potential_boussinesq=False, **common),
    )
    plasma_difference = max(
        float(jnp.max(jnp.abs(left - right)))
        for left, right in (
            (boussinesq.rhs.ion_density, non_boussinesq.rhs.ion_density),
            (boussinesq.rhs.electron_density, non_boussinesq.rhs.electron_density),
            (boussinesq.rhs.ion_pressure, non_boussinesq.rhs.ion_pressure),
            (boussinesq.rhs.electron_pressure, non_boussinesq.rhs.electron_pressure),
            (boussinesq.rhs.ion_momentum, non_boussinesq.rhs.ion_momentum),
            (boussinesq.rhs.vorticity, non_boussinesq.rhs.vorticity),
        )
    )
    neutral_difference = max(
        float(jnp.max(jnp.abs(left - right)))
        for left, right in (
            (boussinesq.rhs.neutral_density, non_boussinesq.rhs.neutral_density),
            (boussinesq.rhs.neutral_pressure, non_boussinesq.rhs.neutral_pressure),
            (boussinesq.rhs.neutral_momentum, non_boussinesq.rhs.neutral_momentum),
        )
    )

    assert plasma_difference > 1.0e-8
    assert neutral_difference < 1.0e-12

    tangent = jax.tree_util.tree_map(lambda value: jnp.ones_like(value) * 1.0e-3, state)

    def objective(candidate: FciDrbState) -> jnp.ndarray:
        result = compute_fci_drb_rhs(
            candidate,
            maps=geometry.maps,
            metric=geometry.metric,
            parameters=FciDrbRhsParameters(
                potential_iterations=8,
                plasma_exb_advection_strength=0.04,
                potential_boussinesq=False,
            ),
        )
        return (
            jnp.sum(result.rhs.ion_density)
            + jnp.sum(result.rhs.electron_pressure)
            + jnp.sum(result.rhs.vorticity)
            + result.potential_residual_l2
        )

    value, derivative = jax.jvp(objective, (state,), (tangent,))

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(derivative))


def _identity_metric_3d(*, nx: int, ny: int, nz: int) -> MetricTensor3D:
    shape = (nx, ny, nz)
    ones = jnp.ones(shape, dtype=jnp.float64)
    zeros = jnp.zeros(shape, dtype=jnp.float64)
    return MetricTensor3D(
        dx=ones * (1.0 / float(nx)),
        dy=ones * (2.0 * np.pi / float(ny)),
        dz=ones * (2.0 * np.pi / float(nz)),
        J=ones,
        Bxy=ones,
        g11=ones,
        g22=ones,
        g33=ones,
        g12=zeros,
        g13=zeros,
        g23=zeros,
        g_11=ones,
        g_22=ones,
        g_33=ones,
        g_12=zeros,
        g_13=zeros,
        g_23=zeros,
    )


def test_fixed_face_spacings_are_shared_and_dynamic_spacings_differentiate():
    from dataclasses import replace

    from drbx.geometry import build_conservative_stencil_from_field, build_rotating_ellipse_geometry

    g = build_rotating_ellipse_geometry((6, 8, 4), limiter_radius=0.6)
    x = jnp.asarray(np.random.default_rng(52).normal(size=g.shape))

    def loss(x, geometry=g):
        grad = build_conservative_stencil_from_field(x, geometry).face_grad
        return sum(jnp.mean(a**2) for a in (grad.x, grad.y, grad.z))

    one = jax.make_jaxpr(loss)(x)
    two = jax.make_jaxpr(lambda a: loss(a) + loss(2 * a))(x)
    # Ignore unrelated constants captured by the derivative operators.
    for shape in ((7, 8, 4), (6, 9, 4), (6, 8, 5)):
        assert sum(a.shape == shape for a in one.consts) == 3
        assert sum(a.shape == shape for a in two.consts) == 3

    def scaled(t):
        return loss(x, replace(g, spacing=replace(g.spacing, dz=t * g.spacing.dz)))

    h = 1e-3
    fd = (8 * (scaled(1 + h) - scaled(1 - h)) - (scaled(1 + 2 * h) - scaled(1 - 2 * h))) / (12 * h)
    assert abs(float(fd)) > 1e-6
    np.testing.assert_allclose(jax.jit(jax.grad(scaled))(1.0), fd, rtol=1e-8)
