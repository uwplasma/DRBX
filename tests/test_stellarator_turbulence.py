"""Gate for stellarator turbulence on closed and open field lines.

A multi-mode seeded four-field run on the rotating ellipse must stay finite and
generate interchange vorticity from the pure-density seed (closed field lines),
and with a toroidal limiter opening the outer flux surfaces the Bohm sheath
sink must drain particles through the open endpoints faster than the closed
run loses them (open field lines). Same seed, same geometry resolution, so the
comparison isolates the open-field-line channel.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from drbx.geometry import (
    ConservativeStencilBuilder,
    build_conservative_stencil_from_field,
    build_island_divertor_geometry,
    build_rotating_ellipse_geometry,
)
from drbx.geometry.island_divertor import IslandDivertorField
from drbx.native import stellarator_turbulence as st
from drbx.native.fci_4_field_rhs import Fci4FieldBlobParameters, Fci4FieldState
from drbx.native.stellarator_turbulence import (
    advance_checked,
    build_four_field_phi_solver,
    checked_step,
    radial_dirichlet_face_bc,
    run_stellarator_turbulence,
)

jax.config.update("jax_enable_x64", True)

SHAPE = (12, 16, 8)
STEPS = 6
DT = 2.0e-3
LIMITER_RADIUS = 0.6


def test_limiter_opens_only_the_scrape_off_layer() -> None:
    geometry = build_rotating_ellipse_geometry(SHAPE, limiter_radius=LIMITER_RADIUS)
    forward = np.asarray(geometry.maps.forward_boundary)
    backward = np.asarray(geometry.maps.backward_boundary)
    x = np.asarray(geometry.grid.x.centers)
    sol = x > LIMITER_RADIUS
    # Open endpoints exactly on the SOL flux surfaces at the limiter planes.
    assert np.array_equal(forward[:, :, -1], np.broadcast_to(sol[:, None], forward[:, :, -1].shape))
    assert np.array_equal(backward[:, :, 0], np.broadcast_to(sol[:, None], backward[:, :, 0].shape))
    assert not forward[:, :, :-1].any()
    assert not backward[:, :, 1:].any()
    # The core stays closed.
    assert not forward[~sol].any() and not backward[~sol].any()


def test_turbulence_grows_closed_and_drains_open() -> None:
    closed_geometry = build_rotating_ellipse_geometry(SHAPE)
    open_geometry = build_rotating_ellipse_geometry(SHAPE, limiter_radius=LIMITER_RADIUS)

    closed = run_stellarator_turbulence(closed_geometry, steps=STEPS, dt=DT, seed=1)
    open_run = run_stellarator_turbulence(open_geometry, steps=STEPS, dt=DT, seed=1, sheath_sink=True)

    for run in (closed, open_run):
        assert np.all(np.isfinite(run.density_frames))
        assert np.all(np.isfinite(run.omega_frames))
        assert float(run.density_frames.min()) > 0.0

    # Closed: the curvature drive generates interchange vorticity from the
    # pure-density multi-mode seed.
    assert float(np.abs(closed.omega_frames[0]).max()) == 0.0
    assert float(np.abs(closed.omega_frames[-1]).max()) > 0.1

    # Open: the Bohm sheath sink acts on the limiter endpoints (positive target
    # flux) and drains particle content faster than the closed run.
    assert open_run.target_flux[-1] > 0.0
    closed_loss = closed.particle_content[0] - closed.particle_content[-1]
    open_loss = open_run.particle_content[0] - open_run.particle_content[-1]
    assert open_loss > 2.0 * max(closed_loss, 0.0)


def test_checked_advance_stops_at_the_first_invalid_step() -> None:
    ones = jnp.ones((2, 2, 2))
    state = Fci4FieldState(density=ones, omega=ones, v_ion_parallel=ones, v_electron_parallel=ones)

    def step(current, phi):  # density 1 -> 0.6 -> 0.2 -> -0.2: the third step is invalid
        return current.replace(density=current.density - 0.4), phi + 1.0

    final, phi, done = advance_checked(jax.jit(checked_step(step)), state, jnp.zeros((2, 2, 2)), 5)
    assert int(done) == 2
    assert np.allclose(final.density, 0.2) and np.allclose(phi, 2.0)


def test_driver_caps_dt_at_the_explicit_limit(capsys) -> None:
    run = run_stellarator_turbulence(build_rotating_ellipse_geometry((6, 8, 4)), steps=3, dt=0.5, seed=1)
    assert "RK4 limits: parallel electron wave" in capsys.readouterr().out
    assert 0.0 < run.times[-1] < 0.5 and np.all(np.isfinite(run.density_frames))


def test_four_field_phi_solver_differentiates_cell_jacobian_under_jit() -> None:
    geometry = build_rotating_ellipse_geometry((3, 4, 3))
    parameters = Fci4FieldBlobParameters(phi_inversion_tol=1e-10, phi_inversion_maxiter=4, phi_inversion_restart=24)
    builder = ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn)
    face_bc = radial_dirichlet_face_bc(geometry)
    omega = jnp.ones(geometry.shape)

    def objective(scale):
        cell_metric = replace(geometry.cell_metric, J=scale * geometry.cell_metric.J)
        solver = build_four_field_phi_solver(
            replace(geometry, cell_metric=cell_metric), parameters,
            conservative_stencil_builder=builder, face_projectors=None,
        )
        return jnp.mean(solver(omega, face_bc=face_bc))

    scale = 1.2
    value, gradient = jax.jit(jax.value_and_grad(objective))(scale)
    assert np.isfinite(value)
    assert abs(float(gradient)) > 1e-6
    evaluate = jax.jit(objective)
    h = 1e-4
    finite_difference = (evaluate(scale + h) - evaluate(scale - h)) / (2.0 * h)
    np.testing.assert_allclose(gradient, finite_difference, rtol=1e-6)


def test_plane_block_preconditioner_cuts_gmres_iterations() -> None:
    from solvax import gmres

    from drbx.native.fci_operators import build_plane_block_preconditioner
    from drbx.native.fci_boundaries import CutWallBC3D

    geometry = build_rotating_ellipse_geometry((8, 12, 6))
    solver = build_four_field_phi_solver(
        geometry, Fci4FieldBlobParameters(phi_inversion_tol=1e-8),
        conservative_stencil_builder=ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn),
        face_projectors=None, use_plane_blocks=True,
    )
    assert solver.plane_preconditioner is not None
    face_bc = radial_dirichlet_face_bc(geometry)
    apply = lambda v: jnp.ravel(solver._apply_A(jnp.reshape(v, geometry.shape), face_bc, CutWallBC3D.empty(), False))  # noqa: E731
    rhs = jnp.ravel(jnp.asarray(np.random.default_rng(0).standard_normal(geometry.shape)))
    plain = gmres(apply, rhs, restart=64, rtol=1e-8, atol=0.0, max_restarts=4)
    preconditioned = gmres(apply, rhs, precond=solver.plane_preconditioner, restart=64, rtol=1e-8, atol=0.0, max_restarts=4)
    assert int(preconditioned.iterations) <= 8 < int(plain.iterations)
    assert np.allclose(preconditioned.x, plain.x, rtol=0.0, atol=1e-6 * float(jnp.max(jnp.abs(plain.x))))
    assert build_plane_block_preconditioner(lambda v: v, (64, 64, 32)) is None


def test_jit_with_array_arguments_matches_jit_without_constants() -> None:
    """Closed-over arrays become arguments of the compiled step; results match jax.jit."""

    from drbx.native.stellarator_turbulence import _jit_with_array_arguments

    table = jax.numpy.asarray(np.linspace(0.0, 1.0, 4096))
    fn = lambda x, y: (jax.numpy.sin(table) * x + table * y, table * y)  # noqa: E731
    x, y = jax.numpy.ones(4096), jax.numpy.full(4096, 2.0)
    hoisted = _jit_with_array_arguments(fn, x, y)
    for got, want in zip(hoisted(x, y), jax.jit(fn)(x, y)):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    # The table is a runtime argument. jax 0.12 also lifts closure constants out
    # of the HLO itself, so check the argument list rather than the HLO size.
    (hoisted_arrays,) = hoisted.args
    assert len(hoisted_arrays) == 1
    np.testing.assert_array_equal(np.asarray(hoisted_arrays[0]), np.asarray(table))


@pytest.mark.parametrize(("shape", "expected"), [((6, 8, 4), 0.0481512), ((24, 32, 16), 0.0068926)])
def test_step_limit_includes_the_radial_parallel_term(shape, expected) -> None:
    # Island-divertor deck resonances. Without b^x d/dx the limits were 0.053681
    # and 0.007247. Walled radial modes reach sin(k_x dx) = 1 for even nx; the
    # periodic set sin(2 pi j / 6) stops at 0.866 and gives 0.048825 at nx = 6.
    geometry = build_island_divertor_geometry(shape, field=IslandDivertorField(resonances=((3, 2, 0.01), (4, 3, 0.01))))
    parameters = Fci4FieldBlobParameters(rho_star=1.0, mi_over_me=st.EmPhysics().mi_over_me)
    state = st.multi_mode_state(geometry, amplitude=0.08, seed=0)

    def limit(density):
        return st.four_field_step_limit(
            Fci4FieldState(density, state.omega, state.v_ion_parallel, state.v_electron_parallel), jnp.zeros(shape), geometry=geometry, parameters=parameters,
            stencil_builder=st.LocalStencilBuilder(st.build_local_stencil_from_field.build_fn),
            boundary_conditions=st.build_free_decay_boundary_conditions(geometry)).dt

    assert float(jax.jit(limit)(state.density)) == pytest.approx(expected, rel=1e-5)
    assert np.all(np.isfinite(np.asarray(jax.grad(limit)(state.density))))
