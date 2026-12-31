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


@pytest.mark.parametrize("inverse", [True, False])
def test_plane_block_preconditioner_cuts_gmres_iterations(inverse: bool) -> None:
    from solvax import gmres

    from drbx.native.fci_operators import build_plane_block_preconditioner
    from drbx.native.fci_boundaries import CutWallBC3D

    geometry = build_rotating_ellipse_geometry((8, 12, 6))
    solver = build_four_field_phi_solver(
        geometry, Fci4FieldBlobParameters(phi_inversion_tol=1e-8),
        conservative_stencil_builder=ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn),
        face_projectors=None, use_plane_blocks=True,
    )
    face_bc = radial_dirichlet_face_bc(geometry)
    if not inverse:
        solver.plane_preconditioner = build_plane_block_preconditioner(
            lambda phi: solver._apply_A(phi, face_bc, CutWallBC3D.empty(), False), geometry.shape, inverse=False)
    assert solver.plane_preconditioner is not None
    apply = lambda v: jnp.ravel(solver._apply_A(jnp.reshape(v, geometry.shape), face_bc, CutWallBC3D.empty(), False))  # noqa: E731
    rhs = jnp.ravel(jnp.asarray(np.random.default_rng(0).standard_normal(geometry.shape)))
    plain = gmres(apply, rhs, restart=64, rtol=1e-8, atol=0.0, max_restarts=4)
    preconditioned = gmres(apply, rhs, precond=solver.plane_preconditioner, restart=64, rtol=1e-8, atol=0.0, max_restarts=4)
    assert int(preconditioned.iterations) <= 8 < int(plain.iterations)
    assert np.allclose(preconditioned.x, plain.x, rtol=0.0, atol=1e-6 * float(jnp.max(jnp.abs(plain.x))))
    true_residual = float(jnp.linalg.norm(apply(preconditioned.x) - rhs))
    assert true_residual <= 1.01e-8 * float(jnp.linalg.norm(rhs))
    with pytest.warns(RuntimeWarning, match="above max_factor_bytes"):
        assert build_plane_block_preconditioner(lambda v: v, (64, 64, 32), max_factor_bytes=2.0e9) is None


def _plane_diagonal_operator(blocks, shape):
    plane = shape[0] * shape[1]

    def apply(field):
        planes = jnp.moveaxis(field, 2, 0).reshape(shape[2], plane)
        return jnp.moveaxis(jnp.einsum("kij,kj->ki", blocks, planes).reshape(shape[2], *shape[:2]), 0, 2)

    return apply


class _FakeDevice:
    def __init__(self, platform: str) -> None:
        self.platform = platform

    def __repr__(self) -> str:
        return f"{self.platform}:fake"


def test_plane_block_cap_policy(monkeypatch) -> None:
    from drbx.native import fci_operators as ops

    shape = (4, 5, 6)
    apply = _plane_diagonal_operator(np.tile(np.eye(20), (6, 1, 1)), shape)
    # An explicit cap is the only test applied, whatever the free memory.
    free = {"host": 0, "gpu": 0}
    monkeypatch.setattr(ops, "available_memory", lambda device=None: free["host" if device is None else "gpu"])
    assert ops.build_plane_block_preconditioner(apply, shape, max_factor_bytes=1.0e6) is not None
    with pytest.warns(RuntimeWarning, match="above max_factor_bytes"):
        assert ops.build_plane_block_preconditioner(apply, shape, max_factor_bytes=1.0e3) is None
    # Without one, the build is skipped and announced when host memory is short.
    with pytest.warns(RuntimeWarning, match="free host memory"):
        assert ops.build_plane_block_preconditioner(apply, shape) is None
    free["host"] = 10**9
    assert ops.build_plane_block_preconditioner(apply, shape) is not None
    # The budget is taken on the device new arrays land on, which is what _target_device returns.
    assert ops._target_device() == next(iter(jnp.zeros(()).devices()))
    gpu = _FakeDevice("gpu")
    monkeypatch.setattr(ops, "_target_device", lambda: gpu)
    with pytest.warns(RuntimeWarning, match=f"free on {gpu}"):  # no free GPU memory
        assert ops.build_plane_block_preconditioner(apply, shape) is None
    free["gpu"] = 1.5e6  # device free memory: limit less live bytes
    assert ops._plane_block_fits(shape, True, gpu)[0]
    free["gpu"] = 0.5e6
    assert not ops._plane_block_fits(shape, True, gpu)[0]
    # Unknown free memory falls back to the fixed 2 GB limit on the blocks.
    free["gpu"] = None
    assert ops._plane_block_fits(shape, True, gpu)[0]
    assert not ops._plane_block_fits((64, 64, 32), True, gpu)[0]
    # With one figure unknown, a lower known budget on the other side still applies, in both directions.
    free["host"], free["gpu"] = 1.0e5, None  # host known and short, device unknown
    fits, why = ops._plane_block_fits(shape, True, gpu)
    assert not fits and "free host memory" in why and "free memory unknown" in why
    free["host"], free["gpu"] = None, 1.0e5  # device known and short, host unknown
    fits, why = ops._plane_block_fits(shape, True, gpu)
    assert not fits and f"free on {gpu}" in why and "free memory unknown" in why
    free["host"], free["gpu"] = None, 1.0e9
    assert ops._plane_block_fits(shape, True, gpu)[0]
    free["host"] = 10**9
    free["host"] = None
    assert "free memory unknown" in ops._plane_block_fits((64, 64, 32), True, _FakeDevice("cpu"))[1]

    # Host memory is split among the tasks of the run on this node.
    free["host"], free["gpu"] = 1_500_000, None  # the build needs about 0.61 MB here
    monkeypatch.delenv("OMPI_COMM_WORLD_LOCAL_SIZE", raising=False)
    monkeypatch.setenv("SLURM_STEP_TASKS_PER_NODE", "1")
    assert ops._plane_block_fits(shape, True, _FakeDevice("cpu"))[0]
    for layout in ("4(x2)", "2,4", "4(x2),2"):
        monkeypatch.setenv("SLURM_STEP_TASKS_PER_NODE", layout)
        assert ops._local_tasks() == 4
        assert not ops._plane_block_fits(shape, True, _FakeDevice("cpu"))[0]
    # A task-aware host budget is already this rank's share. GPU budgets stay local.
    def per_task(device=None, *, local_tasks=1):
        if device is None:
            assert local_tasks == 4
            return 1_500_000
        assert device is gpu and local_tasks == 1
        return 1_500_000

    monkeypatch.setattr(ops, "available_memory", per_task)
    assert ops._free_bytes(None) == ops._free_bytes(gpu) == 1_500_000
    assert ops._plane_block_fits(shape, True, _FakeDevice("cpu"))[0]
    assert ops._plane_block_fits(shape, True, gpu)[0]
    monkeypatch.delenv("SLURM_STEP_TASKS_PER_NODE")

    def broken(device=None):
        raise OSError("unreadable")

    monkeypatch.setattr(ops, "available_memory", broken)  # a failed reading counts as unknown
    assert ops._plane_block_fits(shape, True, gpu)[0]


@pytest.mark.parametrize("inverse", [True, False])
@pytest.mark.parametrize("defect", ["zero", "rank_deficient", "condition_1e16", "non_finite"])
def test_bad_plane_block_is_announced(inverse: bool, defect: str) -> None:
    from drbx.native.fci_operators import build_plane_block_preconditioner

    shape = (4, 5, 6)
    rng = np.random.default_rng(2)
    blocks = np.tile(np.eye(20), (6, 1, 1))
    left, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    right, _ = np.linalg.qr(rng.standard_normal((20, 20)))
    blocks[3] = {"zero": np.zeros((20, 20)), "non_finite": np.full((20, 20), np.nan),
                 "rank_deficient": rng.standard_normal((20, 19)) @ rng.standard_normal((19, 20)),
                 "condition_1e16": left * np.geomspace(1.0, 1.0e-16, 20) @ right}[defect]
    expected = "non-finite values" if defect == "non_finite" else "singular or ill-conditioned"
    with pytest.warns(RuntimeWarning, match=expected) as caught:
        assert build_plane_block_preconditioner(_plane_diagonal_operator(blocks, shape), shape, inverse=inverse) is None
    assert len(caught) == 1 and caught[0].filename == __file__  # once, attributed to the caller


@pytest.mark.parametrize("inverse", [True, False])
@pytest.mark.parametrize("condition", [1.0e2, 1.0e10])
def test_plane_block_preconditioner_inverts_a_plane_diagonal_operator(inverse: bool, condition: float) -> None:
    """With no coupling between toroidal planes the block-Jacobi preconditioner is the exact inverse.

    The blocks have a prescribed condition number; both the stored inverse and
    the LU path recover x from A x to the backward-stable bound cond * eps.
    """

    from drbx.native.fci_operators import build_plane_block_preconditioner

    shape = (4, 5, 6)
    plane = shape[0] * shape[1]
    rng = np.random.default_rng(1)
    left, _ = np.linalg.qr(rng.standard_normal((shape[2], plane, plane)))
    right, _ = np.linalg.qr(rng.standard_normal((shape[2], plane, plane)))
    blocks = left * np.geomspace(1.0, 1.0 / condition, plane) @ right

    apply = _plane_diagonal_operator(blocks, shape)
    precondition = build_plane_block_preconditioner(apply, shape, inverse=inverse)
    x = jnp.asarray(rng.standard_normal(shape))
    error = np.linalg.norm(precondition(jnp.ravel(apply(x))) - jnp.ravel(x)) / np.linalg.norm(x)
    assert error < 100.0 * condition * np.finfo(np.float64).eps


def test_potential_solve_that_misses_its_tolerance_stops_the_run(monkeypatch) -> None:
    """A GMRES solve that does not reach its tolerance returns NaN, and the driver stops with a message."""

    from dataclasses import replace

    import drbx.native.stellarator_turbulence as turbulence

    geometry = build_rotating_ellipse_geometry((8, 12, 6), limiter_radius=0.6)
    builder = ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn)
    face_bc = radial_dirichlet_face_bc(geometry)
    omega = jnp.asarray(np.random.default_rng(0).standard_normal(geometry.shape))
    starved = Fci4FieldBlobParameters(phi_inversion_tol=1e-14, phi_inversion_maxiter=1, phi_inversion_restart=1)
    solver = build_four_field_phi_solver(geometry, starved, conservative_stencil_builder=builder,
                                         face_projectors=None, use_plane_blocks=False)
    assert solver.require_converged and not np.any(np.isfinite(np.asarray(solver(-omega, face_bc=face_bc))))
    solver = build_four_field_phi_solver(geometry, Fci4FieldBlobParameters(), conservative_stencil_builder=builder,
                                         face_projectors=None, use_plane_blocks=True)
    assert np.all(np.isfinite(np.asarray(solver(-omega, face_bc=face_bc))))

    original = turbulence.build_four_field_phi_solver
    monkeypatch.setattr(turbulence, "build_four_field_phi_solver", lambda geometry, parameters, **kwargs: original(
        geometry, replace(parameters, phi_inversion_tol=1e-14, phi_inversion_maxiter=1, phi_inversion_restart=1),
        **kwargs))
    with pytest.raises(FloatingPointError, match="misses its GMRES tolerance"):
        turbulence.run_stellarator_turbulence(geometry, steps=1, dt=1e-3, amplitude=0.08)


def _matrix_solver(tol: float, maxiter: int, restart: int):
    solver = build_four_field_phi_solver(
        build_rotating_ellipse_geometry((8, 12, 6)), Fci4FieldBlobParameters(phi_inversion_tol=tol),
        conservative_stencil_builder=ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn),
        face_projectors=None, use_plane_blocks=False,
    )
    solver.maxiter, solver.restart = maxiter, restart
    return solver


def test_convergence_guard_covers_tangent_and_transpose_solves() -> None:
    """Every GMRES call is guarded: primal, the tangent solve of jvp and the transpose solve of grad.

    A = S D S^-1 is non-symmetric; its eigenvector b is solved exactly by one
    GMRES iteration, while the random right-hand sides of the derivative solves
    are not. With a one-iteration budget the primal converges and each
    derivative is NaN; with a full budget both derivatives match dense solves.
    """

    rng = np.random.default_rng(4)
    n = 20
    basis = np.eye(n) + 0.3 * rng.standard_normal((n, n))
    matrix = jnp.asarray(basis @ np.diag(np.arange(1.0, n + 1)) @ np.linalg.inv(basis))
    easy = jnp.asarray(basis[:, 0])
    hard, weight = jnp.asarray(rng.standard_normal(n)), jnp.asarray(rng.standard_normal(n))
    zeros = jnp.zeros(n)

    def solve_with(solver):
        return lambda rhs: solver._gmres_flat(lambda v: matrix @ v, rhs, zeros)[0]

    starved = solve_with(_matrix_solver(1e-10, 1, 1))
    primal, tangent = jax.jit(lambda s: jax.jvp(lambda t: starved(easy + t * hard), (s,), (1.0,)))(0.0)
    assert np.allclose(primal, np.linalg.solve(matrix, easy)) and np.all(np.isnan(tangent))
    value, gradient = jax.jit(jax.value_and_grad(lambda rhs: weight @ starved(rhs)))(easy)
    assert np.isfinite(float(value)) and np.all(np.isnan(gradient))
    assert np.all(np.isnan(jax.jit(starved)(hard)))

    full = solve_with(_matrix_solver(1e-12, 50, 20))
    _, tangent = jax.jit(lambda s: jax.jvp(lambda t: full(easy + t * hard), (s,), (1.0,)))(0.0)
    np.testing.assert_allclose(tangent, np.linalg.solve(matrix, hard), rtol=1e-9, atol=1e-12)
    gradient = jax.jit(jax.grad(lambda rhs: weight @ full(rhs)))(easy)
    np.testing.assert_allclose(gradient, np.linalg.solve(matrix.T, weight), rtol=1e-9, atol=1e-12)
    # A zero right-hand side returns the exact 0 even from a nonzero guess, also as the tangent
    # right-hand side of a warm-started primal solve with atol = 0.
    solver = _matrix_solver(1e-10, 1, 1)
    assert np.array_equal(solver._gmres_flat(lambda v: matrix @ v, zeros, jnp.ones(n))[0], zeros)
    warm = _matrix_solver(1e-12, 50, 20)
    _, tangent = jax.jit(lambda s: jax.jvp(
        lambda t: warm._gmres_flat(lambda v: matrix @ v, easy + t * zeros, jnp.ones(n))[0], (s,), (1.0,)))(0.0)
    assert np.array_equal(tangent, zeros)
    # The guard acts on the flag, not only on non-finite output: the starved solve is finite without it.
    solver.require_converged = False
    unguarded = jax.jit(lambda rhs: solver._gmres_flat(lambda v: matrix @ v, rhs, zeros)[0])(hard)
    assert np.all(np.isfinite(unguarded)) and np.linalg.norm(matrix @ unguarded - hard) > 1e-10 * np.linalg.norm(hard)


def test_convergence_guard_covers_the_vjp_with_respect_to_operator_parameters() -> None:
    """d/dp [w . A(p)^-1 b] = -(A^-T w) . (E x) with A(p) = A0 + p E; NaN when the transpose solve is starved."""

    rng = np.random.default_rng(5)
    n = 20
    basis = np.eye(n) + 0.3 * rng.standard_normal((n, n))
    base = jnp.asarray(basis @ np.diag(np.arange(1.0, n + 1)) @ np.linalg.inv(basis))
    direction = jnp.asarray(rng.standard_normal((n, n)))
    rhs, weight = jnp.asarray(basis[:, 0]), jnp.asarray(rng.standard_normal(n))

    def objective(solver):
        return lambda p: weight @ solver._gmres_flat(lambda v: (base + p * direction) @ v, rhs, jnp.zeros(n))[0]

    value, gradient = jax.jit(jax.value_and_grad(objective(_matrix_solver(1e-10, 1, 1))))(0.0)
    assert np.isfinite(float(value)) and np.isnan(float(gradient))
    gradient = jax.jit(jax.grad(objective(_matrix_solver(1e-12, 50, 20))))(0.0)
    x = np.linalg.solve(base, rhs)
    np.testing.assert_allclose(gradient, -np.linalg.solve(base.T, weight) @ (direction @ x), rtol=1e-9)


def test_electromagnetic_recorder_stops_on_a_non_finite_potential(monkeypatch) -> None:
    import drbx.native.stellarator_turbulence as turbulence
    from drbx.native.electromagnetic import EmPhysics, FciEmClosure

    monkeypatch.setattr(FciEmClosure, "solve_apar", lambda self, density, *a, **k: jnp.full_like(density, jnp.nan))
    geometry = build_rotating_ellipse_geometry((8, 12, 6), limiter_radius=0.6)
    with pytest.raises(FloatingPointError, match="electromagnetic diagnostics got a non-finite phi or A_par"):
        turbulence.run_stellarator_turbulence(geometry, steps=1, dt=1e-3, physics=EmPhysics(electromagnetic=True))


@pytest.mark.parametrize("field", ["density", "omega"])
def test_recorder_rejects_overflow_in_state_frames(monkeypatch, field) -> None:
    import drbx.native.stellarator_turbulence as turbulence

    def advance(_advance, state, phi, count, _dt):
        huge = jnp.full_like(state.density, 2.0 * float(np.finfo(np.float32).max))
        return state.replace(**{field: huge}), phi, count

    monkeypatch.setattr(turbulence, "advance_checked", advance)
    geometry = build_rotating_ellipse_geometry((6, 8, 4))
    with pytest.raises(FloatingPointError, match=rf"{field}.*float32"):
        turbulence.run_stellarator_turbulence(geometry, steps=1, dt=1e-3)


def test_recorder_rejects_finite_apar_that_overflows_the_saved_frame(monkeypatch) -> None:
    import drbx.native.stellarator_turbulence as turbulence
    from drbx.native.electromagnetic import EmPhysics, FciEmClosure

    huge = 2.0 * float(np.finfo(np.float32).max)
    monkeypatch.setattr(FciEmClosure, "solve_apar", lambda self, density, *a, **k: jnp.full_like(density, huge))
    geometry = build_rotating_ellipse_geometry((8, 12, 6), limiter_radius=0.6)
    with pytest.raises(FloatingPointError, match="A_par.*float32"):
        turbulence.run_stellarator_turbulence(geometry, steps=1, dt=1e-3, physics=EmPhysics(electromagnetic=True))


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


def test_ampere_rejects_an_unconverged_solve() -> None:
    """A finite first GMRES iterate is insufficient for a nonuniform source."""
    geometry = build_rotating_ellipse_geometry((6, 8, 6), limiter_radius=0.6)
    closure = st.build_fci_em_closure(
        geometry, st.EmPhysics(electromagnetic=True, ampere_iterations=1),
        conservative_stencil_builder=ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn),
        maxiter=1, restart=1,
    )
    zero = jnp.zeros(geometry.shape)
    solve = jax.jit(lambda w: closure.solve_apar(jnp.ones_like(w), zero, w))
    np.testing.assert_array_equal(solve(zero), zero)
    assert jnp.isnan(solve(jnp.arange(zero.size, dtype=zero.dtype).reshape(zero.shape))).all()
    for bad in (jnp.inf, -jnp.inf, 1e308):
        assert jnp.isnan(solve(zero.at[2, 3, 1].set(bad))).all()


@pytest.mark.parametrize("boundary", [st.radial_dirichlet_face_bc, st.radial_neumann_face_bc])
def test_full_density_ampere_with_nonzero_boundary(boundary) -> None:
    """Compare the field and its density and wall response to a dense solve."""
    g = build_rotating_ellipse_geometry((6, 8, 6), limiter_radius=0.6)
    physics = st.EmPhysics(electromagnetic=True, ampere_tol=1e-11)
    closure = st.build_fci_em_closure(
        g, physics, conservative_stencil_builder=ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn),
    )
    bc = boundary(g)
    wall = bc.value_x.at[0].set(0.001).at[-1].set(-0.0003)
    zero = jnp.zeros(g.shape)
    phase = jnp.arange(zero.size).reshape(g.shape)
    velocity = jnp.cos(phase)
    n = 3.0 + 0.3 * jnp.sin(phase)
    solver = closure.solver

    def solve(t):
        return solver(physics.beta * t * n * velocity, face_bc=bc.replace(value_x=t * wall),
                      diagonal_shift=physics.beta * physics.mi_over_me * t * n)

    def apply(a):
        return solver._apply_A(a, bc.replace(value_x=wall), solver.cut_wall_bc, False)

    with pytest.raises(ValueError, match="shape"):
        solver(zero, diagonal_shift=n[0])
    with pytest.raises(ValueError, match="diagnostics"):
        solver(zero, diagonal_shift=n, return_diagnostics=True)

    lift = apply(zero)
    assert np.linalg.norm(lift) > 0
    matrix = np.asarray(jax.jacfwd(apply)(zero)).reshape(zero.size, zero.size)
    mass = physics.beta * physics.mi_over_me
    assert solver.regularization_epsilon == 0
    matrix = matrix + np.diag(np.ravel(mass * n))
    rhs = np.ravel(physics.beta * n * velocity - lift)
    expected = np.linalg.solve(matrix, rhs)
    tangent = np.linalg.solve(matrix, rhs - mass * np.ravel(n) * expected)
    field, response = jax.jit(lambda t: jax.jvp(solve, (t,), (1.0,)))(1.0)
    assert np.linalg.norm(matrix @ field.ravel() - rhs) < 2e-11 * np.linalg.norm(rhs)
    np.testing.assert_allclose(field.ravel(), expected, atol=1e-12, rtol=1e-8)
    np.testing.assert_allclose(response.ravel(), tangent, atol=1e-12, rtol=1e-8)
    projected = jax.jit(jax.grad(lambda t: jnp.sum(velocity * solve(t))))(1.0)
    np.testing.assert_allclose(projected, np.ravel(velocity) @ tangent, atol=1e-12, rtol=1e-8)


def test_ampere_plane_blocks_use_conducting_wall_and_reference_shift(monkeypatch):
    """The blocks for A_par are those for phi, which has the same wall, plus the shift."""
    physics = st.EmPhysics(electromagnetic=True, reference_density=1.7)
    geometry = build_rotating_ellipse_geometry((6, 8, 6), limiter_radius=0.6)
    actions = []

    def probe(apply, shape, **kwargs):
        actions.append(apply(jnp.ones(shape)))

    class SetupComplete(Exception):
        pass

    def stop(*args, **kwargs):
        raise SetupComplete

    monkeypatch.setattr(st, "build_plane_block_preconditioner", probe)
    monkeypatch.setattr(st, "multi_mode_state", stop)
    with pytest.raises(SetupComplete):
        st.run_stellarator_turbulence(geometry, steps=1, dt=1e-3, physics=physics)
    assert len(actions) == 2
    assert np.max(np.abs(actions[0])) > 0
    np.testing.assert_allclose(actions[1] - actions[0], physics.beta * physics.mi_over_me * physics.reference_density,
                               rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("axis", [1, 2])
def test_periodic_face_normal_derivative_uses_unique_faces(axis) -> None:
    geometry = build_rotating_ellipse_geometry((6, 8, 12))
    builder = ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn)
    n = geometry.shape[axis]
    h = 2 * np.pi / n
    angle = (np.indices(geometry.shape)[axis] + 0.5) * h

    def gradient(field):
        stencil = builder(field, geometry, periodic_axes=(False, True, True))
        return getattr(stencil.face_grad, "xyz"[axis])[..., axis]

    # Face averaging and centered differentiation each have a known Fourier factor.
    field = jnp.asarray(np.sin(angle))
    grad, tangent = jax.jvp(jax.jit(gradient), (field,), (jnp.asarray(np.cos(angle)),))
    factor = np.cos(h / 2) * np.sin(h) / h
    faces = np.indices(grad.shape)[axis] * h
    np.testing.assert_allclose(grad, factor * np.cos(faces), atol=1e-13)
    np.testing.assert_allclose(tangent, -factor * np.sin(faces), atol=1e-13)


def test_state_is_valid_rejects_runaway_field_and_preserves_ad() -> None:
    ones = jnp.ones((2, 2, 2), dtype=jnp.float64)
    normal = Fci4FieldState(density=ones, omega=ones, v_ion_parallel=ones, v_electron_parallel=ones)
    runaway = normal.replace(density=jnp.full((2, 2, 2), 7.0e157, dtype=jnp.float64))
    phi = jnp.zeros((2, 2, 2), dtype=jnp.float64)

    assert bool(st._state_is_valid(normal, phi))
    assert not bool(st._state_is_valid(runaway, phi))
    assert bool(st._state_is_valid(runaway, phi, max_abs_field=None))

    def step(current, cur_phi, scale):
        return current.replace(density=current.density + scale * 0.1), cur_phi + scale * 0.2

    def loss(scale, max_abs_field):
        carry = (jnp.zeros((), dtype=jnp.int32), normal, phi, jnp.asarray(True))
        _done, out_state, out_phi, _ok = checked_step(step, max_abs_field=max_abs_field)(carry, scale)
        return jnp.sum(out_state.density**2 + out_phi**2)

    g_guarded = jax.jit(jax.grad(lambda s: loss(s, st.DEFAULT_MAX_ABS_FIELD)))(1.5)
    g_unguarded = jax.jit(jax.grad(lambda s: loss(s, None)))(1.5)
    np.testing.assert_allclose(g_guarded, g_unguarded, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("bad_max", [0, 0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False])
def test_max_abs_field_validation_rejects_invalid_values(bad_max) -> None:
    ones = jnp.ones((2, 2, 2), dtype=jnp.float64)
    state = Fci4FieldState(density=ones, omega=ones, v_ion_parallel=ones, v_electron_parallel=ones)
    phi = jnp.zeros((2, 2, 2), dtype=jnp.float64)

    with pytest.raises(ValueError, match="max_abs_field"):
        st._state_is_valid(state, phi, max_abs_field=bad_max)

    with pytest.raises(ValueError, match="max_abs_field"):
        checked_step(lambda s, p: (s, p), max_abs_field=bad_max)

    with pytest.raises(ValueError, match="max_abs_field"):
        run_stellarator_turbulence(
            build_rotating_ellipse_geometry((4, 6, 4)), steps=1, dt=1.0e-4, seed=0, max_abs_field=bad_max,
        )


def test_em_guardrail_valid_run_passes() -> None:
    geometry_ok = build_rotating_ellipse_geometry((4, 6, 4))
    run = run_stellarator_turbulence(
        geometry_ok, steps=1, dt=1.0e-4, seed=0,
        physics=st.EmPhysics(electromagnetic=True, beta=1.0e-3),
    )
    assert run.energies is not None
    assert np.all(np.isfinite(run.energies))
    assert np.all(run.energies[:, 1] >= -1.0e-12)


@pytest.mark.parametrize(
    ("mock_energies", "match"),
    [
        ((1.0, -849.0, 1.0, 1.0), "negative magnetic energy"),
        ((1.0, float("nan"), 1.0, 1.0), "non-finite electromagnetic energies"),
        ((1.0, float("inf"), 1.0, 1.0), "non-finite electromagnetic energies"),
    ],
)
def test_em_guardrail_aborts_on_invalid_em_energies(monkeypatch, mock_energies, match) -> None:
    monkeypatch.setattr(st, "em_energies", lambda *args, **kwargs: mock_energies)
    with pytest.raises(FloatingPointError, match=match):
        run_stellarator_turbulence(
            build_rotating_ellipse_geometry((4, 6, 4)), steps=1, dt=1.0e-4, seed=0,
            physics=st.EmPhysics(electromagnetic=True, beta=1.0e-3),
        )
