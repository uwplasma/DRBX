"""Reusable four-field stellarator turbulence driver (closed and open field lines).

A thin, reusable harness around the validated four-field interchange RK4 step:
seed a multi-mode density perturbation on a stellarator FCI geometry (rotating
ellipse, island divertor, ...) and let the curvature drive develop
turbulence-like interchange dynamics. On an open geometry (endpoint masks set,
e.g. via ``limiter_radius`` or traced island-divertor masks) a Bohm sheath
density sink drains the open-endpoint cells each step, so the scrape-off layer
empties onto the target while the core stays closed.

Public pieces, each reusable on its own:

- :func:`build_free_decay_boundary_conditions` -- Dirichlet phi / Neumann
  fields at the radial walls, bundled as :class:`FourFieldBoundaryConditions`;
- :func:`build_four_field_phi_solver` -- the GMRES perpendicular-Laplacian
  inverter used by the phi inversion;
- :func:`four_field_rk4_step` -- one classic RK4 step of the four-field blob
  RHS (``compute_4field_blob_rhs``), carrying the phi guess between stages;
- :func:`multi_mode_state` -- the seeded multi-mode initial state;
- :func:`run_stellarator_turbulence` -- the full loop, returning a
  :class:`TurbulenceRun` with frames and particle/sheath-flux traces.

Used by ``tests/test_stellarator_turbulence.py`` and
``tests/test_island_divertor.py`` (fast physics gates). The example scripts in
``examples/stellarator/`` show the same anatomy written out step by step.
"""

from __future__ import annotations

import math
import time
import warnings
from functools import partial
from typing import Callable, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .._status import console_status, quiet_status
from ..geometry import (
    ConservativeStencilBuilder,
    FciGeometry3D,
    LocalStencilBuilder,
    RegularFaceGeometry3D,
    build_conservative_stencil_from_field,
    build_curvature_coefficients,
    build_local_stencil_from_field,
)
from .fci_4_field_rhs import (
    Fci4FieldBlobParameters,
    Fci4FieldState,
    compute_4field_blob_rhs,
)
from .fci_boundaries import (
    BC_DIRICHLET,
    BC_NEUMANN,
    BoundaryFaceBC3D,
    CutWallBC3D,
    CutWallGeometry3D,
    FourFieldBoundaryConditions,
)
from ..fci._shared import _take_stencil_finite_difference
from .fci_operators import (
    PerpLaplacianInverseSolver,
    build_perp_laplacian_face_projectors,
    build_plane_block_preconditioner,
)
from .electromagnetic import EmPhysics, FciEmClosure, build_fci_em_closure, em_energies
from .fci_sheath_recycling import compute_fci_sheath_recycling

TEMPERATURE = 1.0  # normalized Te = Ti for the sheath sound speed
SHEATH_DENSITY_FLOOR = 1.0e-4  # positivity floor after the sheath sink

__all__ = [
    "TEMPERATURE",
    "SHEATH_DENSITY_FLOOR",
    "FourFieldBoundaryConditions",
    "TurbulenceRun",
    "advance_checked",
    "apply_sheath_sink",
    "build_free_decay_boundary_conditions",
    "StepLimit",
    "build_four_field_phi_solver",
    "checked_step",
    "four_field_rk4_step",
    "four_field_step_limit",
    "multi_mode_state",
    "radial_dirichlet_face_bc",
    "radial_neumann_face_bc",
    "run_stellarator_turbulence",
]


def radial_dirichlet_face_bc(geometry: FciGeometry3D) -> BoundaryFaceBC3D:
    """Zero-Dirichlet at the two radial (x) walls; periodic elsewhere."""

    face = RegularFaceGeometry3D.unit(geometry)
    return BoundaryFaceBC3D(
        kind_x=jnp.zeros_like(face.x_area, dtype=jnp.int32).at[0].set(BC_DIRICHLET).at[-1].set(BC_DIRICHLET),
        kind_y=jnp.zeros_like(face.y_area, dtype=jnp.int32),
        kind_z=jnp.zeros_like(face.z_area, dtype=jnp.int32),
        value_x=jnp.zeros_like(face.x_area, dtype=jnp.float64),
        value_y=jnp.zeros_like(face.y_area, dtype=jnp.float64),
        value_z=jnp.zeros_like(face.z_area, dtype=jnp.float64),
        mask_x=jnp.zeros_like(face.x_open_mask, dtype=bool).at[0].set(True).at[-1].set(True),
        mask_y=jnp.zeros_like(face.y_open_mask, dtype=bool),
        mask_z=jnp.zeros_like(face.z_open_mask, dtype=bool),
    )


def radial_neumann_face_bc(geometry: FciGeometry3D) -> BoundaryFaceBC3D:
    """Zero-Neumann at the two radial (x) walls; periodic elsewhere."""

    face = RegularFaceGeometry3D.unit(geometry)
    return BoundaryFaceBC3D(
        kind_x=jnp.zeros_like(face.x_area, dtype=jnp.int32).at[0].set(BC_NEUMANN).at[-1].set(BC_NEUMANN),
        kind_y=jnp.zeros_like(face.y_area, dtype=jnp.int32),
        kind_z=jnp.zeros_like(face.z_area, dtype=jnp.int32),
        value_x=jnp.zeros_like(face.x_area, dtype=jnp.float64),
        value_y=jnp.zeros_like(face.y_area, dtype=jnp.float64),
        value_z=jnp.zeros_like(face.z_area, dtype=jnp.float64),
        mask_x=jnp.zeros_like(face.x_open_mask, dtype=bool).at[0].set(True).at[-1].set(True),
        mask_y=jnp.zeros_like(face.y_open_mask, dtype=bool),
        mask_z=jnp.zeros_like(face.z_open_mask, dtype=bool),
    )


def build_free_decay_boundary_conditions(geometry: FciGeometry3D) -> FourFieldBoundaryConditions:
    """Free-decay walls: Dirichlet phi = 0, zero-Neumann for the evolved fields."""

    neumann = radial_neumann_face_bc(geometry)
    return FourFieldBoundaryConditions(
        phi_face_bc=radial_dirichlet_face_bc(geometry),
        density_face_bc=neumann,
        omega_face_bc=neumann,
        v_ion_parallel_face_bc=neumann,
        v_electron_parallel_face_bc=neumann,
    )


def build_four_field_phi_solver(
    geometry: FciGeometry3D,
    parameters: Fci4FieldBlobParameters,
    *,
    conservative_stencil_builder: ConservativeStencilBuilder,
    face_projectors: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None,
    use_plane_blocks: bool = False,
    place: Callable | None = None,
    block_mesh=None,
    global_blocks: bool = False,
) -> PerpLaplacianInverseSolver:
    """Build the GMRES inverter for the perpendicular Laplacian.

    Enable ``use_plane_blocks`` only for fixed geometry with setup outside JAX
    transformations. The block probe assembles dense matrices on the host.
    """

    solver = PerpLaplacianInverseSolver(
        geometry,
        conservative_stencil_builder,
        tol=float(parameters.phi_inversion_tol),
        maxiter=int(parameters.phi_inversion_maxiter),
        restart=int(parameters.phi_inversion_restart),
        face_projectors=face_projectors,
        regular_face_geometry=RegularFaceGeometry3D.unit(geometry),
        cut_wall_geometry=CutWallGeometry3D.empty(),
        cut_wall_bc=CutWallBC3D.empty(),
        periodic_axes=(False, True, True),
        pin_point=None,
        pin_value=0.0,
        project_mean_zero=False,
        target_mean_phi=None,
        regularization_epsilon=0.0,
        gmres_debug=False,
        # Hot-loop configuration: skip the per-solve host-synced residual
        # check so the phi inversion (and any step built on it) can run fully
        # inside jit. The validation harnesses build their own solvers with
        # check_residual=True. A solve that misses the tolerance returns NaN,
        # which the checked step stops on.
        check_residual=False,
        require_converged=True,
    )
    solver.plane_major = place is not None
    if use_plane_blocks:
        face_bc = radial_dirichlet_face_bc(geometry)
        solver.plane_preconditioner = build_plane_block_preconditioner(
            lambda phi: solver._apply_A(phi, face_bc, CutWallBC3D.empty(), False),
            geometry.shape, place=place, mesh=block_mesh, global_blocks=global_blocks,
        )
    return solver


def four_field_rk4_step(
    state: Fci4FieldState,
    *,
    geometry: FciGeometry3D,
    timestep: float,
    parameters: Fci4FieldBlobParameters,
    curvature_coefficients: jnp.ndarray,
    stencil_builder: LocalStencilBuilder,
    conservative_stencil_builder: ConservativeStencilBuilder,
    boundary_conditions: FourFieldBoundaryConditions,
    phi_face_projectors: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray] | None,
    phi_inverse_solver: PerpLaplacianInverseSolver,
    phi_guess: jnp.ndarray | None = None,
    electromagnetic: FciEmClosure | None = None,
) -> tuple[Fci4FieldState, jnp.ndarray]:
    """One classic RK4 step of the four-field blob RHS.

    The electrostatic potential from each stage seeds the GMRES phi inversion of
    the next, so passing the returned phi back in as ``phi_guess`` keeps the
    inversion warm across steps. Returns ``(next_state, phi_of_last_stage)``.
    """

    common_kwargs = dict(
        geometry=geometry,
        stencil_builder=stencil_builder,
        conservative_stencil_builder=conservative_stencil_builder,
        parameters=parameters,
        curvature_coefficients=curvature_coefficients,
        boundary_conditions=boundary_conditions,
        phi_face_projectors=phi_face_projectors,
        phi_inverse_solver=phi_inverse_solver,
        gmres_debug=False,
        return_phi=True,
        electromagnetic=electromagnetic,
    )

    # The four stages run in a fori_loop so the RHS and its GMRES solve are
    # traced once, and on GPU compiled once. XLA:CPU compiles the rolled loop
    # 4x slower with 4x the memory at 24x32x16 (272 s, 26 GB), so it is
    # unrolled there.
    stage_offset = jnp.array([0.5, 0.5, 1.0, 0.0])
    stage_weight = jnp.array([1.0, 2.0, 2.0, 1.0]) / 6.0

    def stage(index, carry):
        stage_state, increment, guess = carry
        rhs, _timings, phi = compute_4field_blob_rhs(stage_state, phi_guess=guess, **common_kwargs)
        return (state.axpy(rhs.rhs, scale=stage_offset[index] * timestep),
                increment.axpy(rhs.rhs, scale=stage_weight[index]), phi)

    guess = jnp.zeros_like(state.density) if phi_guess is None else phi_guess
    unroll = 4 if jax.default_backend() == "cpu" else 1
    _stage, increment, phi = jax.lax.fori_loop(0, 4, stage, (state, state.zeros_like(), guess), unroll=unroll)
    return state.axpy(increment, scale=timestep), phi


class StepLimit(NamedTuple):
    """Largest stable classic-RK4 step of the four-field model, overall and per mechanism."""

    dt: jnp.ndarray
    parallel_electron_wave: jnp.ndarray
    exb_advection: jnp.ndarray
    diffusion: jnp.ndarray


RK4_IMAGINARY_AXIS = 2.0 * np.sqrt(2.0)  # RK4 stability interval on the imaginary axis
RK4_REAL_AXIS = 2.785                    # and on the negative real axis


def four_field_step_limit(
    state: Fci4FieldState,
    phi: jnp.ndarray,
    *,
    geometry: FciGeometry3D,
    parameters: Fci4FieldBlobParameters,
    stencil_builder: LocalStencilBuilder,
    boundary_conditions: FourFieldBoundaryConditions,
) -> StepLimit:
    """Explicit RK4 step limit from local Fourier bounds on the rate of each term.

    Parallel electron wave: for every cell and every poloidal/toroidal grid
    mode, ``|k_par| sqrt(mi/me (Te + B^2/(n k_perp^2)))`` with central-difference
    wavenumbers and the lowest radial mode ``pi / L_x`` in ``k_perp`` (the
    second term is the electrostatic shear-Alfven coupling through the
    vorticity). The radial part of ``k_par`` is ``b^x sin(k_x dx) / dx`` over the
    walled radial modes ``k_x dx = pi j / nx`` (``j = 1..nx`` for Dirichlet phi,
    ``0..nx-1`` for the Neumann fields); it adds ``|b^x| max_j sin(pi j / nx) / dx``,
    with either sign, to the poloidal/toroidal part. E x B advection: ``sum_i |v_E^i| / dx_i``. Perpendicular
    diffusion: ``4 D_max sum_i (g^ii - b^i b^i) / dx_i^2``. Waves and advection
    are imaginary, diffusion real, so
    ``dt = 1 / ((wave + exb) / 2.83 + diffusion / 2.79)``.
    """

    metric = geometry.cell_metric
    spacing = jnp.stack([geometry.spacing.dx, geometry.spacing.dy, geometry.spacing.dz], axis=-1)
    bmag = jnp.asarray(geometry.cell_bfield.Bmag, dtype=jnp.float64)
    b_unit = jnp.asarray(geometry.cell_bfield.B_contra, dtype=jnp.float64) / bmag[..., None]
    g_contra = jnp.stack([metric.g11, metric.g22, metric.g33], axis=-1)
    nx, ny, nz = geometry.shape

    radial_length = jnp.sum(jnp.sqrt(metric.g_11) * geometry.spacing.dx, axis=0, keepdims=True)
    k_radial_sq = metric.g11 * (jnp.pi / radial_length) ** 2
    shear_alfven = bmag**2 / jnp.maximum(state.density, jnp.finfo(jnp.float64).tiny)
    dx, dy, dz = spacing[..., 0], spacing[..., 1], spacing[..., 2]
    k_x_max = np.sin(np.pi * (nx // 2) / nx) / dx
    toroidal = jnp.arange(-(nz // 2), nz // 2 + 1)

    def mode_rate(m):
        k_y = 2.0 * jnp.pi * m / (ny * dy)
        k_z = 2.0 * jnp.pi * toroidal[:, None, None, None] / (nz * dz)
        k_par = b_unit[..., 1] * jnp.sin(k_y * dy) / dy + b_unit[..., 2] * jnp.sin(k_z * dz) / dz
        k_par = jnp.abs(k_par) + jnp.abs(b_unit[..., 0]) * k_x_max
        k_perp_sq = k_radial_sq + metric.g22 * (2.0 * jnp.sin(0.5 * k_y * dy) / dy) ** 2
        speed_sq = parameters.mi_over_me * (parameters.Te + shear_alfven / k_perp_sq)
        return jnp.max(jnp.abs(k_par) * jnp.sqrt(speed_sq))

    wave = jnp.max(jax.lax.map(mode_rate, jnp.arange(ny // 2 + 1)))

    stencil = stencil_builder(phi, geometry, periodic_axes=(False, True, True),
                              face_bc=boundary_conditions.phi_face_bc)
    dphi = jnp.stack([_take_stencil_finite_difference(a) for a in (stencil.x, stencil.y, stencil.z)], axis=-1)
    b_covariant = jnp.einsum("...ij,...j->...i", metric.g_cov, b_unit)
    v_exb = jnp.cross(b_covariant, dphi) / (metric.J * parameters.rho_star * bmag)[..., None]
    exb = jnp.max(jnp.sum(jnp.abs(v_exb) / spacing, axis=-1))

    diffusivity = max(parameters.density_perp_diffusion, parameters.omega_perp_diffusion,
                      parameters.v_ion_parallel_perp_diffusion, parameters.v_electron_parallel_perp_diffusion)
    diffusion = 4.0 * diffusivity * jnp.max(jnp.sum((g_contra - b_unit**2) / spacing**2, axis=-1))
    tiny = jnp.finfo(jnp.float64).tiny
    return StepLimit(
        dt=1.0 / ((wave + exb) / RK4_IMAGINARY_AXIS + diffusion / RK4_REAL_AXIS),
        parallel_electron_wave=RK4_IMAGINARY_AXIS / jnp.maximum(wave, tiny),
        exb_advection=RK4_IMAGINARY_AXIS / jnp.maximum(exb, tiny),
        diffusion=RK4_REAL_AXIS / jnp.maximum(diffusion, tiny),
    )


def _jit_with_array_arguments(fn, *example_args, min_size: int = 1024, place: Callable | None = None):
    """``jax.jit(fn)`` with distributed and large floating-point arrays ``fn`` closes over passed as runtime arguments.

    Plain ``jax.jit`` compiles the arrays a closure captures (geometry, metric
    and solver data) into the program as constants: 19 M characters of HLO
    for the four-field step at 24x32x16. Tracing once with ``example_args``
    and evaluating that jaxpr under ``jax.jit`` makes the floating-point ones
    with at least ``min_size`` entries arguments. Split and remote arrays
    always travel as arguments, including small integer pivot tables. Returns a
    ``functools.partial`` of the jitted function over those arrays, each
    passed through ``place`` (a device placement) when it is given.
    """

    closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*example_args)
    out_tree = jax.tree.structure(out_shape)
    # Local integer and boolean tables (stencil indices, masks) stay constants:
    # passing them as arguments made the CPU step 1.6x slower at 24x32x16.
    hoist = [
        (isinstance(c, jax.Array) and (not c.is_fully_addressable or not c.is_fully_replicated))
        or (jnp.issubdtype(jnp.result_type(c), jnp.floating) and jnp.size(c) >= min_size)
        for c in closed.consts
    ]
    hoisted = [c for c, h in zip(closed.consts, hoist) if h]
    if place is not None:
        hoisted = [place(c) for c in hoisted]

    def evaluate(values, *args):
        values = iter(values)
        consts = [next(values) if h else c for c, h in zip(closed.consts, hoist)]
        return jax.tree.unflatten(out_tree, jax.core.eval_jaxpr(closed.jaxpr, consts, *jax.tree.leaves(args)))

    return partial(jax.jit(evaluate), hoisted)


def apply_sheath_sink(
    state: Fci4FieldState,
    geometry: FciGeometry3D,
    dt: float,
    *,
    temperature: float = TEMPERATURE,
) -> tuple[Fci4FieldState, jnp.ndarray]:
    """Bohm sheath density sink on the open-endpoint cells (explicit Euler).

    Returns the drained state and the total ion particle loss rate of the
    *pre-sink* state (the instantaneous sheath flux to the target).
    """

    temperature_field = jnp.full(geometry.shape, float(temperature))
    sheath = compute_fci_sheath_recycling(state.density, temperature_field, temperature_field, geometry.maps)
    drained = Fci4FieldState(
        density=jnp.maximum(state.density - dt * sheath.ion_particle_loss, SHEATH_DENSITY_FLOOR),
        omega=state.omega,
        v_ion_parallel=state.v_ion_parallel,
        v_electron_parallel=state.v_electron_parallel,
    )
    return drained, sheath.total_ion_particle_loss


DEFAULT_MAX_ABS_FIELD = 1.0e12


def _validate_max_abs_field(max_abs_field: float | None) -> float | None:
    """Validate ``max_abs_field`` as ``None`` or a finite positive float."""
    if max_abs_field is None:
        return None
    if isinstance(max_abs_field, bool):
        raise ValueError(f"max_abs_field must be None or a finite positive number, got {max_abs_field!r}")
    try:
        value = float(max_abs_field)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_abs_field must be None or a finite positive number, got {max_abs_field!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"max_abs_field must be None or a finite positive number, got {max_abs_field!r}")
    return value


def _state_is_valid(
    state: Fci4FieldState,
    phi: jnp.ndarray,
    *,
    max_abs_field: float | None = DEFAULT_MAX_ABS_FIELD,
) -> jnp.ndarray:
    max_abs_field = _validate_max_abs_field(max_abs_field)
    fields = [value for _name, value in state.field_items()] + [phi]
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(field)) for field in fields]))
    valid = finite & (jnp.min(state.density) > 0.0)
    if max_abs_field is not None:
        bounded = jnp.all(jnp.stack([jnp.max(jnp.abs(field)) <= max_abs_field for field in fields]))
        valid = valid & bounded
    return valid


def checked_step(
    step: Callable[..., tuple[Fci4FieldState, jnp.ndarray]],
    *,
    max_abs_field: float | None = DEFAULT_MAX_ABS_FIELD,
) -> Callable:
    """Wrap ``step(state, phi, *args) -> (state, phi)`` as a step on the carry ``(count, state, phi, ok)``.

    ``ok`` turns False at the first result with a non-finite field, a
    non-positive density, or any field exceeding ``max_abs_field`` (which
    defaults to :data:`DEFAULT_MAX_ABS_FIELD` for both electrostatic and
    electromagnetic runs; pass ``None`` to disable the magnitude bound); from
    then on the carry keeps the last valid state and its potential and
    ``count`` stops. Jit it once and advance it with :func:`advance_checked`.
    """
    max_abs_field = _validate_max_abs_field(max_abs_field)

    def advance(carry, *args):
        done, current, current_phi, ok = carry
        candidate, candidate_phi = step(current, current_phi, *args)
        ok = ok & _state_is_valid(candidate, candidate_phi, max_abs_field=max_abs_field)
        keep = lambda new, old: jnp.where(ok, new, old)  # noqa: E731
        return (done + ok.astype(done.dtype), jax.tree_util.tree_map(keep, candidate, current),
                keep(candidate_phi, current_phi), ok)

    return advance


def advance_checked(checked: Callable, state: Fci4FieldState, phi: jnp.ndarray, steps: int,
                    *args) -> tuple[Fci4FieldState, jnp.ndarray, jnp.ndarray]:
    """Take up to ``steps`` steps of ``checked = jax.jit(checked_step(step))`` without a host sync.

    Returns the last valid state, its potential and the number of valid steps;
    compare the count with ``steps`` on the host to detect a failure (steps
    after a failure repeat the failed one and are discarded). The loop is on
    the host because XLA:CPU compiles a ``lax.while_loop`` around the step's
    GMRES loops badly: over 117 GB on jax 0.6.2 (while-loop simplifier) and
    15 s longer on jax 0.12.1 at 12x16x8.
    """

    # A weakly typed 0 would make the second call compile again.
    carry = (jnp.zeros((), dtype=jnp.int32), state, phi, jnp.asarray(True))
    for _ in range(steps):
        carry = checked(carry, *args)
    done, state, phi, _ok = carry
    return state, phi, done


def _summary(state: Fci4FieldState) -> str:
    return (f"min n = {float(jnp.min(state.density)):.3e}, max|omega| = {float(jnp.max(jnp.abs(state.omega))):.3e}, "
            f"max|V_e| = {float(jnp.max(jnp.abs(state.v_electron_parallel))):.3e}")


def _invalid_step_message(last_valid: Fci4FieldState, failed: Fci4FieldState, failed_phi: jnp.ndarray,
                          step_index: int, time_value: float, dt: float,
                          *, max_abs_field: float | None = DEFAULT_MAX_ABS_FIELD) -> str:
    fields = [*failed.field_items(), ("phi", failed_phi)]
    bad = [name for name, field in fields if not bool(jnp.all(jnp.isfinite(field)))]
    if bad:
        reason = f"non-finite {', '.join(bad)}"
    elif float(jnp.min(failed.density)) <= 0.0:
        reason = f"min density {float(jnp.min(failed.density)):.3e} <= 0"
    elif max_abs_field is not None:
        runaway = [f"{name}={float(jnp.max(jnp.abs(field))):.3e}"
                   for name, field in fields if float(jnp.max(jnp.abs(field))) > max_abs_field]
        reason = f"runaway field(s) > {max_abs_field:.3e}: {', '.join(runaway)}"
    else:
        reason = "invalid state"
    if "phi" in bad:
        reason += " (a potential solve that misses its GMRES tolerance returns NaN)"
    return (f"four-field run stopped at step {step_index} (t = {time_value:.6g}, dt = {dt:.3g}): {reason}. "
            f"Last valid step: {_summary(last_valid)}. Reduce dt.")


def multi_mode_state(
    geometry: FciGeometry3D,
    *,
    amplitude: float = 0.08,
    seed: int = 0,
    modes: tuple[tuple[int, int], ...] = ((2, 1), (3, 2), (4, 1), (5, 3)),
) -> Fci4FieldState:
    """Seed a random-phase multi-mode density perturbation with a radial envelope."""

    rng = np.random.default_rng(seed)
    x = np.asarray(geometry.grid.x.centers)[:, None, None]
    theta = np.asarray(geometry.grid.y.centers)[None, :, None]
    zeta = np.asarray(geometry.grid.z.centers)[None, None, :]
    x_norm = (x - x.min()) / (x.max() - x.min())
    envelope = np.sin(np.pi * x_norm)
    perturbation = np.zeros(geometry.shape)
    for m, n in modes:
        perturbation += rng.uniform(0.5, 1.0) * np.cos(m * theta + n * zeta + rng.uniform(0, 2 * np.pi))
    density = 1.0 + amplitude * envelope * perturbation
    zeros = jnp.zeros(geometry.shape, dtype=jnp.float64)
    return Fci4FieldState(density=jnp.asarray(density), omega=zeros,
                          v_ion_parallel=zeros, v_electron_parallel=zeros)


def toroidal_devices(shape: tuple[int, int, int], shard_toroidal: bool | Literal["global"]) -> tuple | None:
    """The devices to split the toroidal axis over, or None to run on one device.

    ``shard_toroidal`` is False (one device), True (all local devices), or "global"
    (all devices in the initialized JAX job). Each device holds the same number of planes.
    """

    if type(shard_toroidal) is not bool and shard_toroidal != "global":
        raise ValueError(f"shard_toroidal must be True, False or 'global', got {shard_toroidal!r}")
    devices = tuple(jax.devices() if shard_toroidal == "global" else jax.local_devices())
    if shard_toroidal is False or len(devices) < 2:
        return None
    nz = int(shape[2])
    if nz % len(devices):
        raise ValueError(f"shard_toroidal: {nz} toroidal planes do not divide among {len(devices)} devices")
    # A cached Gloo collective on one rank and a fresh compile on another
    # can hang on replay (jax-ml/jax#42734). Keep the guard on later versions
    # until warm replay is verified. Do not change process-wide JAX settings.
    if (shard_toroidal == "global" and devices[0].platform == "cpu"
            and jax.process_count() > 1 and jax.__version_info__[:3] >= (0, 12, 1)
            and jax.config.jax_enable_compilation_cache and jax.config.jax_compilation_cache_dir):
        raise RuntimeError(
            "Cached multi-process CPU collectives can hang on JAX 0.12.1. "
            "DRBX also guards later versions pending verification. "
            "Set DRBX_DISABLE_COMPILATION_CACHE=1 and JAX_ENABLE_COMPILATION_CACHE=false "
            "before starting every rank."
        )
    return devices


def toroidal_placement(shape: tuple[int, int, int], devices: tuple) -> Callable:
    """Place an array on ``devices``: split along its toroidal axis, replicated otherwise.

    Fields of shape (nx, ny, nz, ...) split their third axis and the stacked
    plane blocks and LU pivots their first; XLA partitions the step from these placements.
    """

    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    nx, ny, nz = (int(v) for v in shape)
    mesh = Mesh(np.asarray(devices), ("z",))

    def place(value):
        value_shape = jnp.shape(value)
        if value_shape[:3] == (nx, ny, nz):
            spec = PartitionSpec(None, None, "z")
        elif value_shape in ((nz, nx * ny, nx * ny), (nz, nx * ny)):
            spec = PartitionSpec("z")
        else:
            spec = PartitionSpec()
        return jax.device_put(value, NamedSharding(mesh, spec))

    return lambda tree: jax.tree.map(place, tree)


class TurbulenceRun(NamedTuple):
    """Density/vorticity frames plus particle-content and sheath-flux traces."""

    density_frames: np.ndarray      # (n_frames, nx, ny, nz), float32
    omega_frames: np.ndarray
    times: np.ndarray
    particle_content: np.ndarray    # Jacobian-weighted total density per frame
    target_flux: np.ndarray         # total sheath ion loss per frame (0 when closed)
    apar_frames: np.ndarray | None = None      # electromagnetic runs: A_par per frame
    energies: np.ndarray | None = None         # electromagnetic runs: (ExB, magnetic, electron, ion) per frame


def run_stellarator_turbulence(geometry: FciGeometry3D, *, steps: int, dt: float,
                               amplitude: float = 0.08, seed: int = 0,
                               sheath_sink: bool = False, frame_stride: int = 1,
                               physics: EmPhysics = EmPhysics(), shard_toroidal: bool | Literal["global"] = False,
                               distributed_blocks: bool = False,
                               max_abs_field: float | None = DEFAULT_MAX_ABS_FIELD,
                               say: Callable[[str], None] = console_status) -> TurbulenceRun:
    """Advance the seeded four-field state; optionally drain open endpoints.

    ``dt`` is the largest step: before every chunk of ``frame_stride`` steps it
    is capped at :func:`four_field_step_limit` of the current state (a status
    line reports each change), so ``times`` holds the actual frame times.
    ``physics.electromagnetic`` adds A_par, magnetic flutter and electron inertia (the evolved
    ``v_electron_parallel`` is then the canonical momentum); the default leaves the electrostatic run unchanged.
    ``shard_toroidal`` splits the state and the plane blocks over the local
    devices along the toroidal axis (see :func:`toroidal_devices`); off by default.
    For electrostatic runs, pass ``shard_toroidal="global"`` on every process
    after initializing JAX distributed. All processes must supply identical
    inputs and run the same collectives. Each receives the full output frames.
    Only one process should write them to a shared file.
    With at least two devices, set ``distributed_blocks=True`` to build
    the plane inverses on their owning devices using SOLVAX. This requires
    the slab block Jacobi API. The memory estimate excludes temporary arrays inside the operator.
    ``max_abs_field`` caps the maximum allowed field magnitude on every step
    for both electrostatic and electromagnetic runs (defaults to
    :data:`DEFAULT_MAX_ABS_FIELD`; must be ``None`` or a finite positive
    number). For electromagnetic runs, a heuristic ``UserWarning`` is emitted
    when ``nz > nx``, and frame energies are checked for finiteness and
    non-negative magnetic energy at recorded frames only (every
    ``frame_stride`` steps plus ``t = 0``).
    """

    max_abs_field = _validate_max_abs_field(max_abs_field)
    if shard_toroidal == "global" and physics.electromagnetic:
        raise ValueError("global toroidal sharding requires electrostatic physics")
    parameters = Fci4FieldBlobParameters(rho_star=1.0, mi_over_me=physics.mi_over_me, phi_inversion_tol=5.0e-5,
                                         phi_inversion_maxiter=100, phi_inversion_restart=200)
    stencil_builder = LocalStencilBuilder(build_local_stencil_from_field.build_fn)
    conservative_builder = ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn)
    boundary_conditions = build_free_decay_boundary_conditions(geometry)
    curvature = build_curvature_coefficients(geometry, periodic_axes=(False, True, True))
    projectors = build_perp_laplacian_face_projectors(geometry)
    devices = toroidal_devices(geometry.shape, shard_toroidal)
    block_mesh = None
    if distributed_blocks:
        if not devices:
            raise ValueError("distributed_blocks requires toroidal sharding on multiple devices")
        from jax.sharding import Mesh

        block_mesh = Mesh(np.asarray(devices), ("z",))
    place = toroidal_placement(geometry.shape, devices) if devices else None
    phi_solver = build_four_field_phi_solver(
        geometry, parameters,
        conservative_stencil_builder=conservative_builder, face_projectors=projectors,
        use_plane_blocks=True, place=place, block_mesh=block_mesh, global_blocks=shard_toroidal == "global",
    )

    closure = build_fci_em_closure(geometry, physics, conservative_stencil_builder=conservative_builder,
                                   face_projectors=projectors)
    # Heuristic warning: nz > nx on the non-SBP A_par Laplacian can be indefinite.
    if closure is not None and geometry.shape[2] > geometry.shape[0]:
        warnings.warn(
            f"Electromagnetic run with nz={geometry.shape[2]} > nx={geometry.shape[0]} on the non-SBP A_par "
            "Laplacian can produce negative eigenvalues and runaway EM states; prefer nz <= nx.",
            UserWarning,
            stacklevel=2,
        )
    temperature = jnp.full(geometry.shape, TEMPERATURE)
    jacobian = np.asarray(geometry.cell_metric.J)
    state = multi_mode_state(geometry, amplitude=amplitude, seed=seed)
    phi_guess = jnp.zeros(geometry.shape, dtype=jnp.float64)
    if place is not None:
        state, phi_guess = place(state), place(phi_guess)
        say(f"[turbulence] toroidal axis split over {len(devices)} devices ({devices[0].platform})")
    density_frames, omega_frames, times, content, flux = [], [], [], [], []

    def step(current, guess, step_dt):
        # The whole RK4 step (four RHS evaluations, each with a GMRES phi
        # inversion) and the sheath sink are sync-free.
        current, guess = four_field_rk4_step(
            current, geometry=geometry, timestep=step_dt, parameters=parameters,
            curvature_coefficients=curvature, stencil_builder=stencil_builder,
            conservative_stencil_builder=conservative_builder,
            boundary_conditions=boundary_conditions, phi_face_projectors=projectors,
            phi_inverse_solver=phi_solver, phi_guess=guess, electromagnetic=closure,
        )
        return (apply_sheath_sink(current, geometry, step_dt)[0], guess) if sheath_sink else (current, guess)

    # Chunks of up to frame_stride checked steps at a traced dt; between
    # chunks the host checks the step count, caps dt at the explicit limit,
    # records a frame and prints progress. The arrays the step closes over are
    # passed as arguments, not compiled in as constants.
    advance = _jit_with_array_arguments(
        checked_step(step, max_abs_field=max_abs_field),
        (jnp.zeros((), dtype=jnp.int32), state, phi_guess, jnp.asarray(True)), dt,
        place=place,
    )
    step_limit = jax.jit(lambda current, guess: four_field_step_limit(
        current, guess, geometry=geometry, parameters=parameters, stencil_builder=stencil_builder,
        boundary_conditions=boundary_conditions))
    apar_frames, energies = [], []

    def frame(field, name, time_value):
        with np.errstate(over="ignore"):
            saved = np.asarray(field, dtype=np.float32)
        if not np.isfinite(saved).all():
            raise FloatingPointError(f"four-field run stopped at t = {time_value:.6g}: {name} is non-finite in float32")
        return saved

    def record(time_value, current):
        n, omega = current.density, current.omega
        if shard_toroidal == "global" and jax.process_count() > 1:
            from jax.experimental.multihost_utils import process_allgather
            n = process_allgather(n, tiled=True)
            omega = process_allgather(omega, tiled=True)
        density_frames.append(frame(n, "density", time_value))
        omega_frames.append(frame(omega, "omega", time_value))
        times.append(time_value)
        content.append(float(np.sum(np.asarray(n, dtype=np.float64) * jacobian)))
        if sheath_sink:
            sheath = compute_fci_sheath_recycling(jnp.asarray(n), temperature, temperature, geometry.maps)
            flux.append(float(sheath.total_ion_particle_loss))
        else:
            flux.append(0.0)
        if closure is not None:
            apar = closure.solve_apar(current.density, current.v_ion_parallel, current.v_electron_parallel,
                                      face_bc=boundary_conditions.v_electron_parallel_face_bc)
            phi = phi_solver(-current.omega, face_bc=boundary_conditions.phi_face_bc)
            if not (bool(jnp.all(jnp.isfinite(phi))) and bool(jnp.all(jnp.isfinite(apar)))):
                raise FloatingPointError(
                    f"four-field run stopped at t = {time_value:.6g}: the electromagnetic diagnostics got a "
                    "non-finite phi or A_par (a potential solve that misses its GMRES tolerance returns NaN)")
            apar_frames.append(frame(apar, "A_par", time_value))
            # Energy finiteness and non-negative E_mag are checked at recorded frames only.
            frame_energies = [float(e) for e in em_energies(closure, current, phi, apar, jacobian)]
            if not np.all(np.isfinite(frame_energies)):
                raise FloatingPointError(
                    f"four-field run stopped at t = {time_value:.6g}: non-finite electromagnetic energies "
                    f"{frame_energies} (finite fields can overflow quadratic energy products)"
                )
            if frame_energies[1] < -1.0e-12:
                raise FloatingPointError(
                    f"four-field run stopped at t = {time_value:.6g}: negative magnetic energy "
                    f"E_mag = {frame_energies[1]:.3e} (indefinite A_par operator or runaway EM state)"
                )
            energies.append(frame_energies)

    record(0.0, state)
    start, last_print, step_index, time_value, step_dt = time.perf_counter(), 0.0, 0, 0.0, dt
    while step_index < steps:
        count = min(frame_stride, steps - step_index)
        limit = step_limit(state, phi_guess)
        capped = min(dt, float(limit.dt))
        if capped != step_dt:
            say(f"[turbulence] step {step_index}: dt = {capped:.4g} (requested {dt:.4g}; RK4 limits: parallel "
                  f"electron wave {float(limit.parallel_electron_wave):.3g}, ExB {float(limit.exb_advection):.3g}, "
                  f"diffusion {float(limit.diffusion):.3g})")
            step_dt = capped
        state_next, phi_next, done = advance_checked(advance, state, phi_guess, count, step_dt)
        if int(done) < count:
            # Rerun the failed step with the same hoisting as the loop, so the
            # stored plane blocks stay arguments instead of compiled constants.
            rerun = _jit_with_array_arguments(step, state_next, phi_next, step_dt, place=place)
            failed, failed_phi = rerun(state_next, phi_next, step_dt)
            raise FloatingPointError(_invalid_step_message(state_next, failed, failed_phi, step_index + int(done) + 1,
                                                           time_value + (int(done) + 1) * step_dt, step_dt,
                                                           max_abs_field=max_abs_field))
        state, phi_guess = state_next, phi_next
        step_index, time_value = step_index + count, time_value + count * step_dt
        record(time_value, state)
        elapsed = time.perf_counter() - start
        if say is not quiet_status and (step_index in (count, steps) or elapsed - last_print >= 10.0):
            say(f"[turbulence] step {step_index}/{steps} t = {time_value:.4g} {_summary(state)} "
                  f"({elapsed:.1f} s)")
            last_print = elapsed

    return TurbulenceRun(np.stack(density_frames), np.stack(omega_frames),
                         np.asarray(times), np.asarray(content), np.asarray(flux),
                         np.stack(apar_frames) if closure is not None else None,
                         np.asarray(energies) if closure is not None else None)
