#!/usr/bin/env python3
"""Run a full seven-field EB blob on a precomputed HSX FCI geometry artifact.

Entry point: ``drbx run <deck.toml>`` (deck with ``[model] backend =
"fci_braginskii"``), which builds one :class:`HsxBlobConfig` and calls :func:`run`.

The construction path is:

    FCI simulation geometry artifact (--geometry)
      -> FciGeometry3D + RLP owner geometry
      -> LocalFciGeometry3D + LocalDomain3D
      -> LocalFciDrbEBRhs.

Geometry is generated separately; this driver only loads it.  The driver
requires a toroidal geometry artifact and uses its radius-dependent angular
agglomeration with the projected fine-grid ``R A_f P`` formulation.
Parallel derivatives always use the artifact's axis-regular FCI maps, and
time advancement always uses IMEX-SSP222.  Physical-wall FCI endpoints
sample operator-specific ghost/leg fills.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Callable, Sequence
import zipfile

# Defaults resolve against the repository checkout, as they did when this
# module was a root script.
SCRIPT_DIR = Path(__file__).resolve().parents[3]
DRBX_SRC = Path(__file__).resolve().parents[2]

from drbx.runtime import configure_jax_runtime  # noqa: E402

configure_jax_runtime(precision="float64")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402
from drbx._status import ConsoleStatus, console_status, primary_status, quiet_status, report_alert  # noqa: E402
from drbx.fci_braginskii.geometry.fci_geometry import (  # noqa: E402
    FciGeometry3D,
    LocalCurvatureFaceCoefficients3D,
    LocalDomain3D,
    LocalFciGeometry3D,
    build_local_curvature_face_coefficients,
    interpolate_B_contravariant,
)
from drbx.fci_braginskii.geometry.fci_simulation_geometry import (  # noqa: E402
    load_fci_simulation_geometry,
)
from drbx.fci_braginskii.native.fci_halo import (  # noqa: E402
    GhostFillWeights1D,
    HaloExchange3D,
    LocalPeriodicTopologyRule3D,
    MetricAwarePhysicalGhostCellFiller3D,
    TopologyHaloFiller3D,
    make_default_topology_halo_filler_3d,
)
from drbx.fci_braginskii.native.fci_sharding import (  # noqa: E402
    MAP_INTERPOLATIONS,
    ShardedFciGeometry3D,
    assemble_local_fci_geometry,
    assemble_single_device_local_fci_geometry,
    build_local_fci_geometries,
    make_shard_mesh,
)
from drbx.fci_braginskii.native.fci_gmres import SolvaxGmresConfig  # noqa: E402
from drbx.fci_braginskii.native.fci_electromagnetic import FciEm  # noqa: E402
from drbx.fci_braginskii.native.fci_parallel_conduction import spitzer_prefactors  # noqa: E402
from drbx.fci_braginskii.native.fci_wall_closure import (  # noqa: E402
    SHEATH_POTENTIALS, WALL_CLOSURES, SheathClosure, balance_mismatch,
)
from drbx.fci_braginskii.native import fci_neutral_fluid, fci_neutrals  # noqa: E402
from drbx.fci_braginskii.native.fci_angular_agglomeration import (  # noqa: E402
    RLP_PACKED_FIELD_COUNT,
    assemble_local_polar_angular_agglomeration_geometry,
    build_sharded_polar_angular_agglomeration_payload,
    empty_angular_agglomeration_boundary_bc,
)
from drbx.fci_braginskii.native.fci_boundaries import (  # noqa: E402
    BC_DIRICHLET,
    BC_NEUMANN,
    LocalBoundaryFaceBC3D,
)
from drbx.fci_braginskii.native.fci_drb_EB_rhs import (  # noqa: E402
    FciDrbEBRhsParameters,
    FciDrbEBState,
    LocalFciDrbEBPhysicalWallBundle,
    LocalFciDrbEBRhs,
    RHS_TERM_FIELD_NAMES,
    RHS_TERM_NAMES,
    prepare_local_fci_drb_eb_state,
)
from drbx.fci_braginskii.native.fci_operators import (  # noqa: E402
    build_local_perp_laplacian_face_projectors,
    expand_local_control_volume_owner_field,
)
from drbx.fci_braginskii.geometry_build.hsx_fci_builder import TopologyDescriptor, _topology_metadata  # noqa: E402
DEFAULT_FILAMENT_CACHE_DIR = SCRIPT_DIR / ".hsx_filament_cache"
PLASMA_OPERATOR_BASELINE = "d340f4d638e0d9495546d1fd2e2c66c1c206704a"
GEOMETRY_PRODUCER_METADATA_KEYS = (
    "fit_sample_shape",
    "radial_degree",
    "vertical_degree",
    "toroidal_modes",
    "metric_mesh_shape",
    "metric_radial_degree",
    "metric_poloidal_modes",
    "metric_toroidal_modes",
    "eta_projection_iterations",
    "metric_spline_degree",
    "mmpde_iterations",
    "axis_core_radius",
    "reference_magnetic_field",
)
FILAMENT_CACHE_FORMAT_VERSION = 2
GMRES_TARGET_TOLERANCE = 1.0e-8
STEP_STATUS_INTERVAL_SECONDS = 5.0


def resolve_gmres_target_tolerance(target: float, acceptance: float, timestep: float) -> float:
    """Inner residual target of the potential solves.

    ``target > 0`` is used as given.  ``target = 0`` ties it to the time
    discretisation: ``10 dt^2`` (the solver error enters a step as dt times the
    residual, the SSP222 local error is dt^3), at most a fifth of the acceptance
    floor and never below ``GMRES_TARGET_TOLERANCE``.
    """

    if target > 0.0:
        return float(target)
    return max(GMRES_TARGET_TOLERANCE, min(0.2 * float(acceptance), 10.0 * float(timestep) ** 2))
# Right preconditioner of the FGMRES phi solves (see SolvaxGmresConfig).  A
# performance-only selector: every kind solves the same system to the same
# GMRES tolerance, so it is a deck key (``gmres_preconditioner``) even though
# the physics-affecting numerics stay fixed production configuration.
GMRES_PRECONDITIONERS = ("none", "auto", "line-u", "line-u-pardiag", "line-uy-pardiag")  # the one place a new preconditioner is added
FCI_BRAGINSKII_BACKEND = "fci_braginskii"
METRIC_FIELDS = (
    "J",
    "g11",
    "g22",
    "g33",
    "g12",
    "g13",
    "g23",
    "g_11",
    "g_22",
    "g_33",
    "g_12",
    "g_13",
    "g_23",
)


FCI_MAP_FIELDS = (
    "forward_x",
    "forward_y",
    "backward_x",
    "backward_y",
    "forward_endpoint_x",
    "forward_endpoint_y",
    "forward_endpoint_z",
    "backward_endpoint_x",
    "backward_endpoint_y",
    "backward_endpoint_z",
    "forward_length",
    "backward_length",
    "forward_boundary",
    "backward_boundary",
)


WALL_LEDGER_COLUMNS = (
    "time", "particle", "parallel_momentum", "electron_energy", "ion_energy",
    "kinetic_energy", "current", "abs_current", "wall_legs", "particle_inventory",
    "electron_energy_inventory", "ion_energy_inventory", "ion_kinetic_inventory",
    "electron_energy_source", "ion_energy_source",
    "momentum_wall", "momentum_leg_pressure", "momentum_source", "momentum_inventory",
    # Over the step ending at this row (NaN on the first row); see
    # ``LocalFciDrbEBRhs.wall_step_check``.  ``applied`` is what the implicit
    # stages did to the owner inventory, ``face`` what the wall-face states
    # of the stage states say the wall removes (independent of the update).
    "step_particle_applied", "step_particle_face", "step_electron_energy_applied",
    "step_electron_energy_face", "step_ion_energy_applied", "step_ion_energy_face",
    "step_momentum_applied", "step_momentum_face", "step_particle_explicit",
    "step_particle_explicit_abs",
)

def topology_descriptor(topology: str) -> TopologyDescriptor:
    selected = str(topology).lower()
    if selected == "toroidal":
        return TopologyDescriptor(
            name="toroidal",
            coordinate_names=("u", "theta", "eta"),
            periodic_axes=(False, True, True),
            axis_regular_axes=(True, False, False),
            logical_extents=((0.0, 1.0), (0.0, 2.0 * np.pi), (0.0, 2.0 * np.pi)),
        )
    raise ValueError(
        f"the HSX backend requires a toroidal geometry artifact, got topology {selected!r}"
    )


_TOROIDAL_TOPOLOGY = topology_descriptor("toroidal")
# Backward-compatible symbols used by the production toroidal runtime path.
PERIODIC_AXES = _TOROIDAL_TOPOLOGY.periodic_axes
AXIS_REGULAR_AXES = _TOROIDAL_TOPOLOGY.axis_regular_axes


def _aggregate_initial_owner_state(
    state: FciDrbEBState,
    host_geometry,
) -> FciDrbEBState:
    """Volume-average raw cells into owners and zero all aliases."""

    topology = host_geometry.topology
    raw_volume = np.asarray(host_geometry.raw_volume, dtype=np.float64)
    aggregate_volume = np.asarray(host_geometry.aggregate_chart_volume, dtype=np.float64)
    owner_mask = np.asarray(topology.is_active_owner, dtype=bool)
    result = {}
    aggregate_ids = np.asarray(topology.aggregate_id, dtype=np.int64).ravel()
    owner_flat_ids = np.flatnonzero(owner_mask.ravel())
    aggregate_volume_flat = aggregate_volume.ravel()
    for name, value in state.field_items():
        raw = np.asarray(value, dtype=np.float64)
        weighted = raw * raw_volume
        owner_sums = np.zeros(raw.size, dtype=np.float64)
        np.add.at(owner_sums, aggregate_ids, weighted.ravel())
        averaged_flat = np.zeros(raw.size, dtype=np.float64)
        averaged_flat[owner_flat_ids] = owner_sums[owner_flat_ids] / np.maximum(
            aggregate_volume_flat[owner_flat_ids], np.finfo(float).tiny
        )
        averaged = averaged_flat.reshape(raw.shape)
        # The explicit mask keeps source slots exactly zero in the runtime
        # state.  All production fields, including Vi and Ve, use the
        # canonical cell-owner basis.
        result[name] = np.where(owner_mask, averaged, 0.0)
    return FciDrbEBState(**result)


def _restore_materialized_cell_owner_state(
    state: FciDrbEBState,
    host_geometry,
) -> tuple[FciDrbEBState, bool]:
    """Invert checkpoint owner materialization exactly when it validates.

    Output checkpoints prolong every canonical cell-owner value to all of its
    member cells.  When every saved member still equals that owner, retaining
    only active-owner slots is the exact inverse and avoids recomputing a
    volume average.  Noncanonical/legacy inputs are returned unchanged so the
    caller can use the general aggregation path.
    """

    topology = host_geometry.topology
    owner_index = np.asarray(topology.owner_index, dtype=np.int32)
    owner_coordinates = tuple(np.moveaxis(owner_index, -1, 0))
    owner_mask = np.asarray(topology.is_active_owner, dtype=bool)
    restored: dict[str, np.ndarray] = {}
    for name, value in state.field_items():
        materialized = np.asarray(value, dtype=np.float64)
        owner_values = materialized[owner_coordinates]
        if not np.array_equal(materialized, owner_values, equal_nan=True):
            return state, False
        restored[name] = np.where(owner_mask, materialized, 0.0)
    return FciDrbEBState(**restored), True


def _materialize_owner_state(state: FciDrbEBState, host_geometry) -> FciDrbEBState:
    """Prolong owner values to the fine grid at output boundaries."""

    topology = host_geometry.topology
    owner_index = np.asarray(topology.owner_index, dtype=np.int32)
    result = {}
    for name, value in state.field_items():
        array = np.asarray(value, dtype=np.float64)
        result[name] = array[tuple(np.moveaxis(owner_index, -1, 0))]
    return FciDrbEBState(**result)


def _materialize_owner_array(array: np.ndarray, host_geometry) -> np.ndarray:
    """Expand a leading-term-axis cell-owner diagnostic array."""

    value = np.asarray(array, dtype=np.float64)
    if host_geometry is None or value.ndim != 4:
        return value
    owner_index = np.asarray(host_geometry.topology.owner_index, dtype=np.int32)
    return value[(slice(None),) + tuple(np.moveaxis(owner_index, -1, 0))]

def _jit(fn):
    """``jax.jit`` with while loops and conditionals run on the GPU.

    XLA otherwise copies the predicate of every ``while`` trip (several per Krylov
    iteration, about 1500 per HSX step) to the host; CUDA-graph conditional nodes
    keep them on the device.
    """
    return jax.jit(fn, compiler_options=(
        {"xla_gpu_enable_command_buffer": "FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CONDITIONAL,WHILE"}
        if jax.default_backend() == "gpu" else None))


def _assert_owner_sparse(state: FciDrbEBState, host_geometry) -> None:
    cell_mask = ~np.asarray(host_geometry.topology.is_active_owner, dtype=bool)
    maximum = max(
        float(np.max(np.abs(np.asarray(value)[mask])) if np.any(mask) else 0.0)
        for name, value in state.field_items()
        for mask in (cell_mask,)
    )
    if maximum > 1.0e-12:
        raise FloatingPointError(
            f"RLP owner-sparse invariant violated: alias magnitude={maximum:.3e}"
        )


def _one_device_geometry(global_geometry, sharded_geometry) -> ShardedFciGeometry3D:
    """Rebuild the sharded geometry on one device, with the same map options."""
    return build_local_fci_geometries(
        global_geometry,
        (1, 1, 1),
        halo_width=int(sharded_geometry.domain.layout.halo_width),
        periodic_axes=sharded_geometry.domain.periodic_axes,
        axis_regular_axes=sharded_geometry.domain.axis_regular_axes,
        map_interpolation=sharded_geometry.map_interpolation,
    )


def build_face_bc_bundle(
    state: FciDrbEBState,
    geometry: LocalFciGeometry3D,
    domain: LocalDomain3D,
    parameters: FciDrbEBRhsParameters,
) -> LocalFciDrbEBPhysicalWallBundle:
    """Build the physical wall bundle on the wall-fitted chart sides.

    Parallel velocities always use no-flow Dirichlet wall traces
    (Vi=Ve=0 primitive face traces); this is the fixed production
    configuration.
    """

    empty = LocalBoundaryFaceBC3D.empty(geometry.layout)
    mask_x = (
        empty.mask_x.at[0]
        .set(domain.runtime_has_physical_lower(0))
        .at[-1]
        .set(domain.runtime_has_physical_upper(0))
    )
    mask_y = (
        empty.mask_y.at[:, 0, :]
        .set(domain.runtime_has_physical_lower(1))
        .at[:, -1, :]
        .set(domain.runtime_has_physical_upper(1))
    )
    neumann = replace(
        empty,
        kind_x=empty.kind_x.at[0].set(BC_NEUMANN).at[-1].set(BC_NEUMANN),
        kind_y=(
            empty.kind_y.at[:, 0, :]
            .set(BC_NEUMANN)
            .at[:, -1, :]
            .set(BC_NEUMANN)
        ),
        mask_x=mask_x,
        mask_y=mask_y,
    )
    dirichlet = replace(
        empty,
        kind_x=(
            empty.kind_x.at[0].set(BC_DIRICHLET).at[-1].set(BC_DIRICHLET)
        ),
        kind_y=(
            empty.kind_y.at[:, 0, :]
            .set(BC_DIRICHLET)
            .at[:, -1, :]
            .set(BC_DIRICHLET)
        ),
        mask_x=mask_x,
        mask_y=mask_y,
    )
    return LocalFciDrbEBPhysicalWallBundle(
        density=neumann,
        phi=dirichlet,
        Te=neumann,
        Ti=neumann,
        Vi=dirichlet,
        Ve=dirichlet,
        vorticity=dirichlet,
    )


def _wrapped_periodic_offset(
    values: np.ndarray,
    reference: float,
    period: float,
) -> np.ndarray:
    """Return signed shortest offsets from ``reference`` on a periodic axis."""

    return (
        np.mod(
            np.asarray(values, dtype=np.float64)
            - float(reference)
            + 0.5 * float(period),
            float(period),
        )
        - 0.5 * float(period)
    )


def _filament_cache_path(
    geometry: FciGeometry3D,
    *,
    cache_dir: Path | None,
    blob_center: tuple[float, float],
    blob_width: float,
    reference_eta: float,
    parallel_half_length: float,
    tracing_substeps_per_plane: int,
) -> Path | None:
    if cache_dir is None:
        return None

    digest = hashlib.sha256()
    digest.update(f"field-aligned-filament-v{FILAMENT_CACHE_FORMAT_VERSION}".encode())
    spec = {
        "shape": list(geometry.shape),
        "blob_center": [float(value) for value in blob_center],
        "blob_width": float(blob_width),
        "reference_eta": float(reference_eta),
        "parallel_half_length": float(parallel_half_length),
        "tracing_substeps_per_plane": int(tracing_substeps_per_plane),
    }
    digest.update(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    )
    for values in (
        geometry.grid.x.centers,
        geometry.grid.y.centers,
        geometry.grid.z.centers,
        geometry.cell_bfield.B_contra,
    ):
        contiguous = np.ascontiguousarray(
            np.asarray(values, dtype=np.float64)
        )
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())

    cache_dir = cache_dir.resolve()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        report_alert(f"[filament-cache] disabled: {error}")
        return None
    return cache_dir / f"hsx_filament_{digest.hexdigest()[:24]}.npz"


def _trace_logical_labels_to_eta_plane(
    geometry: FciGeometry3D,
    *,
    reference_eta: float,
    tracing_substeps_per_plane: int,
    periodic_axes: tuple[bool, bool, bool] = PERIODIC_AXES,
    axis_regular_axes: tuple[bool, bool, bool] = AXIS_REGULAR_AXES,
    min_abs_b_eta: float = 1.0e-8,
    say: Callable[[str], None] = console_status,
) -> tuple[np.ndarray, np.ndarray]:
    """Backtrace every cell center to one eta plane in a single JAX solve."""

    grid = geometry.grid
    shape = geometry.shape
    eta_lower = float(grid.z.faces[0])
    eta_upper = float(grid.z.faces[-1])
    eta_period = eta_upper - eta_lower
    reference_eta = (
        np.mod(float(reference_eta) - eta_lower, eta_period) + eta_lower
    )

    u, v, eta = np.meshgrid(
        np.asarray(grid.x.centers, dtype=np.float64),
        np.asarray(grid.y.centers, dtype=np.float64),
        np.asarray(grid.z.centers, dtype=np.float64),
        indexing="ij",
    )
    offset_from_reference = _wrapped_periodic_offset(
        eta,
        reference_eta,
        eta_period,
    )
    trace_delta = -offset_from_reference.reshape(-1)
    points = np.stack((u, v, eta), axis=-1).reshape(-1, 3)

    minimum_eta_width = float(
        np.min(np.asarray(grid.z.widths, dtype=np.float64))
    )
    maximum_plane_count = max(
        1,
        int(np.ceil(np.max(np.abs(trace_delta)) / minimum_eta_width)),
    )
    integration_steps = max(
        1,
        maximum_plane_count * int(tracing_substeps_per_plane),
    )
    step_per_cell = trace_delta / float(integration_steps)

    u_lower = jnp.asarray(grid.x.faces[0], dtype=jnp.float64)
    u_upper = jnp.asarray(grid.x.faces[-1], dtype=jnp.float64)
    v_lower = jnp.asarray(grid.y.faces[0], dtype=jnp.float64)
    v_upper = jnp.asarray(grid.y.faces[-1], dtype=jnp.float64)
    v_period = v_upper - v_lower
    b_eta_floor = jnp.asarray(float(min_abs_b_eta), dtype=jnp.float64)

    def trace_all(
        initial_points: jax.Array,
        per_cell_step: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        initial_alive = jnp.ones(initial_points.shape[0], dtype=bool)

        def normalize_topology(values: jax.Array) -> jax.Array:
            result = values
            if axis_regular_axes[0]:
                reflected = result[..., 0] < u_lower
                result = result.at[..., 0].set(
                    jnp.where(reflected, 2.0 * u_lower - result[..., 0], result[..., 0])
                )
                result = result.at[..., 1].set(
                    jnp.where(reflected, result[..., 1] + jnp.pi, result[..., 1])
                )
            if periodic_axes[1]:
                result = result.at[..., 1].set(
                    jnp.mod(result[..., 1] - v_lower, v_period) + v_lower
                )
            return result

        def rhs(values: jax.Array) -> jax.Array:
            values = normalize_topology(values)
            b_contra = interpolate_B_contravariant(
                geometry,
                values,
                periodic_axes=periodic_axes,
                boundary_value=jnp.nan,
            )
            b_eta = b_contra[..., 2]
            safe_b_eta = jnp.where(
                jnp.abs(b_eta) < b_eta_floor,
                jnp.where(b_eta < 0.0, -b_eta_floor, b_eta_floor),
                b_eta,
            )
            return jnp.stack(
                (
                    b_contra[..., 0] / safe_b_eta,
                    b_contra[..., 1] / safe_b_eta,
                    jnp.ones_like(safe_b_eta),
                ),
                axis=-1,
            )

        def body(
            _index: int,
            carry: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            state, alive = carry
            step = per_cell_step[:, None]
            k1 = rhs(state)
            k2 = rhs(state + 0.5 * step * k1)
            k3 = rhs(state + 0.5 * step * k2)
            k4 = rhs(state + step * k3)
            candidate = state + (step / 6.0) * (
                k1 + 2.0 * k2 + 2.0 * k3 + k4
            )
            candidate = normalize_topology(candidate)
            finite = jnp.all(jnp.isfinite(candidate), axis=-1)
            in_cross_section = (
                (candidate[:, 0] >= u_lower)
                & (candidate[:, 0] <= u_upper)
                & (
                    periodic_axes[1]
                    | (
                        (candidate[:, 1] >= v_lower)
                        & (candidate[:, 1] <= v_upper)
                    )
                )
            )
            next_alive = alive & finite & in_cross_section
            next_state = jnp.where(next_alive[:, None], candidate, state)
            return next_state, next_alive

        return jax.lax.fori_loop(
            0,
            integration_steps,
            body,
            (initial_points, initial_alive),
        )

    say(
        "[initialization] compiling one-time full-torus field-line label trace "
        f"({integration_steps} RK4 substeps, {int(np.prod(shape))} cells)",
    )
    trace_start = time.perf_counter()
    traced_points, valid = jax.jit(trace_all)(
        jnp.asarray(points, dtype=jnp.float64),
        jnp.asarray(step_per_cell, dtype=jnp.float64),
    )
    jax.block_until_ready((traced_points, valid))
    say(
        f"[initialization] field-line labels traced in "
        f"{time.perf_counter() - trace_start:.3f} s",
    )
    return (
        np.asarray(traced_points, dtype=np.float64).reshape(shape + (3,)),
        np.asarray(valid, dtype=bool).reshape(shape),
    )


def build_field_aligned_filament_profile(
    geometry: FciGeometry3D,
    *,
    blob_center: tuple[float, float],
    blob_width: float,
    reference_eta: float,
    parallel_half_length: float,
    tracing_substeps_per_plane: int,
    cache_dir: Path | None,
    rebuild_cache: bool,
    periodic_axes: tuple[bool, bool, bool] = PERIODIC_AXES,
    axis_regular_axes: tuple[bool, bool, bool] = AXIS_REGULAR_AXES,
    say: Callable[[str], None] = console_status,
) -> jnp.ndarray:
    """Build a finite, seam-safe filament from backtraced field-line labels."""

    eta_lower = float(geometry.grid.z.faces[0])
    eta_upper = float(geometry.grid.z.faces[-1])
    eta_period = eta_upper - eta_lower
    reference_eta = (
        np.mod(float(reference_eta) - eta_lower, eta_period) + eta_lower
    )
    cache_path = _filament_cache_path(
        geometry,
        cache_dir=cache_dir,
        blob_center=blob_center,
        blob_width=blob_width,
        reference_eta=reference_eta,
        parallel_half_length=parallel_half_length,
        tracing_substeps_per_plane=tracing_substeps_per_plane,
    )

    profile = None
    if cache_path is not None and cache_path.is_file() and not rebuild_cache:
        try:
            load_start = time.perf_counter()
            with np.load(cache_path, allow_pickle=False) as cached:
                if (
                    int(cached["format_version"].item())
                    != FILAMENT_CACHE_FORMAT_VERSION
                ):
                    raise ValueError("filament cache format mismatch")
                candidate = np.asarray(cached["profile"], dtype=np.float64)
            if candidate.shape != geometry.shape:
                raise ValueError(
                    f"cached profile shape {candidate.shape} != {geometry.shape}"
                )
            if not np.all(np.isfinite(candidate)):
                raise ValueError("cached profile contains nonfinite values")
            profile = candidate
            say(
                f"[filament-cache] loaded {cache_path} in "
                f"{time.perf_counter() - load_start:.3f} s",
            )
        except (
            EOFError,
            KeyError,
            OSError,
            ValueError,
            zipfile.BadZipFile,
        ) as error:
            report_alert(
                f"[filament-cache] ignored ({error}); rebuilding",
            )

    if profile is None:
        traced_points, valid = _trace_logical_labels_to_eta_plane(
            geometry,
            reference_eta=reference_eta,
            tracing_substeps_per_plane=tracing_substeps_per_plane,
            periodic_axes=periodic_axes,
            axis_regular_axes=axis_regular_axes,
            say=say,
        )
        eta = np.asarray(geometry.grid.z.centers, dtype=np.float64)
        parallel_offset = _wrapped_periodic_offset(
            eta,
            reference_eta,
            eta_period,
        )
        absolute_offset = np.abs(parallel_offset)
        envelope = np.where(
            absolute_offset < float(parallel_half_length),
            np.cos(
                0.5
                * np.pi
                * absolute_offset
                / float(parallel_half_length)
            )
            ** 2,
            0.0,
        )
        u_centers = np.asarray(
            geometry.grid.x.centers,
            dtype=np.float64,
        )
        v_centers = np.asarray(
            geometry.grid.y.centers,
            dtype=np.float64,
        )
        u_mesh, v_mesh = np.meshgrid(
            u_centers,
            v_centers,
            indexing="ij",
        )
        center_fit_width = max(
            0.5 * float(blob_width),
            1.5
            * max(
                float(np.max(np.asarray(geometry.grid.x.widths))),
                float(np.max(np.asarray(geometry.grid.y.widths))),
            ),
        )
        if axis_regular_axes[0]:
            center_distance_squared = (
                traced_points[..., 0] ** 2
                + float(blob_center[0]) ** 2
                - 2.0
                * traced_points[..., 0]
                * float(blob_center[0])
                * np.cos(traced_points[..., 1] - float(blob_center[1]))
            )
        else:
            center_distance_squared = (
                (traced_points[..., 0] - float(blob_center[0])) ** 2
                + (traced_points[..., 1] - float(blob_center[1])) ** 2
            )
        center_weights = np.exp(
            -center_distance_squared / (2.0 * center_fit_width**2)
        ) * valid
        weight_sum = np.sum(center_weights, axis=(0, 1))
        if np.any(weight_sum <= np.finfo(np.float64).tiny):
            raise RuntimeError(
                "the requested filament center could not be traced to every "
                "supported eta plane"
            )
        center_u = np.sum(
            center_weights * u_mesh[:, :, None],
            axis=(0, 1),
        ) / weight_sum
        if axis_regular_axes[0]:
            center_v = np.arctan2(
                np.sum(center_weights * np.sin(v_mesh[:, :, None]), axis=(0, 1)),
                np.sum(center_weights * np.cos(v_mesh[:, :, None]), axis=(0, 1)),
            )
            perpendicular_distance_squared = (
                u_centers[:, None, None] ** 2
                + center_u[None, None, :] ** 2
                - 2.0
                * u_centers[:, None, None]
                * center_u[None, None, :]
                * np.cos(v_centers[None, :, None] - center_v[None, None, :])
            )
        else:
            center_v = np.sum(
                center_weights * v_mesh[:, :, None],
                axis=(0, 1),
            ) / weight_sum
            perpendicular_distance_squared = (
                (u_centers[:, None, None] - center_u[None, None, :]) ** 2
                + (v_centers[None, :, None] - center_v[None, None, :]) ** 2
            )
        perpendicular_profile = np.exp(
            -perpendicular_distance_squared / (2.0 * float(blob_width) ** 2)
        )
        profile = perpendicular_profile * envelope[None, None, :]
        say(
            "[initialization] field-aligned filament: "
            f"reference_eta={reference_eta:.6e}, "
            f"parallel_half_length={float(parallel_half_length):.6e}, "
            f"trace_valid={100.0 * float(np.mean(valid)):.2f}%, "
            f"profile_max={float(np.max(profile)):.6e}, "
            f"center_u=[{float(np.min(center_u)):.3f}, "
            f"{float(np.max(center_u)):.3f}], "
            f"center_v=[{float(np.min(center_v)):.3f}, "
            f"{float(np.max(center_v)):.3f}]",
        )
        if cache_path is not None:
            try:
                np.savez_compressed(
                    cache_path,
                    format_version=np.asarray(
                        FILAMENT_CACHE_FORMAT_VERSION,
                        dtype=np.int64,
                    ),
                    profile=np.asarray(profile, dtype=np.float64),
                )
                say(f"[filament-cache] written to {cache_path}")
            except OSError as error:
                report_alert(f"[filament-cache] write failed: {error}")

    if say is not quiet_status:
        b_contra = np.asarray(
            geometry.cell_bfield.B_contra,
            dtype=np.float64,
        )
        bmag = np.asarray(geometry.cell_bfield.Bmag, dtype=np.float64)
        gradient = np.stack(
            np.gradient(
                profile,
                np.asarray(geometry.grid.x.centers, dtype=np.float64),
                np.asarray(geometry.grid.y.centers, dtype=np.float64),
                np.asarray(geometry.grid.z.centers, dtype=np.float64),
                edge_order=2,
            ),
            axis=-1,
        )
        grad_parallel = np.sum((b_contra / bmag[..., None]) * gradient, axis=-1)
        say(
            "[initialization] sampled filament parallel gradient: "
            f"rms={float(np.sqrt(np.mean(grad_parallel**2))):.6e}, "
            f"max={float(np.max(np.abs(grad_parallel))):.6e}",
        )
    return jnp.asarray(profile, dtype=jnp.float64)


def build_initial_state(
    geometry: FciGeometry3D,
    *,
    initialization: str,
    density_amplitude: float,
    temperature_amplitude: float,
    blob_center: tuple[float, float],
    blob_width: float,
    blob_reference_eta: float,
    blob_parallel_half_length: float,
    fieldline_substeps_per_plane: int,
    filament_cache_dir: Path | None,
    rebuild_filament_cache: bool,
    toroidal_perturbation_amplitude: float = 0.0,
    toroidal_perturbation_mode: int = 1,
    toroidal_perturbation_phase: float = 0.0,
    periodic_axes: tuple[bool, bool, bool] = PERIODIC_AXES,
    axis_regular_axes: tuple[bool, bool, bool] = AXIS_REGULAR_AXES,
    say: Callable[[str], None] = console_status,
) -> FciDrbEBState:
    if initialization == "field-aligned":
        profile = build_field_aligned_filament_profile(
            geometry,
            blob_center=blob_center,
            blob_width=blob_width,
            reference_eta=blob_reference_eta,
            parallel_half_length=blob_parallel_half_length,
            tracing_substeps_per_plane=fieldline_substeps_per_plane,
            cache_dir=filament_cache_dir,
            rebuild_cache=rebuild_filament_cache,
            periodic_axes=periodic_axes,
            axis_regular_axes=axis_regular_axes,
            say=say,
        )
    elif initialization == "logical":
        u = jnp.asarray(
            geometry.grid.x.centers,
            dtype=jnp.float64,
        )[:, None, None]
        v = jnp.asarray(
            geometry.grid.y.centers,
            dtype=jnp.float64,
        )[None, :, None]
        if axis_regular_axes[0]:
            distance_squared = (
                u**2
                + float(blob_center[0]) ** 2
                - 2.0
                * u
                * float(blob_center[0])
                * jnp.cos(v - float(blob_center[1]))
            )
        else:
            distance_squared = (
                (u - float(blob_center[0])) ** 2
                + (v - float(blob_center[1])) ** 2
            )
        profile_2d = jnp.exp(
            -distance_squared / (2.0 * float(blob_width) ** 2)
        )
        eta = jnp.asarray(
            geometry.grid.z.centers,
            dtype=jnp.float64,
        )[None, None, :]
        toroidal_modulation = 1.0 + float(
            toroidal_perturbation_amplitude
        ) * jnp.cos(
            int(toroidal_perturbation_mode) * eta
            + float(toroidal_perturbation_phase)
        )
        profile = jnp.broadcast_to(
            profile_2d * toroidal_modulation,
            geometry.shape,
        )
    else:
        raise ValueError(f"unknown initialization mode {initialization!r}")

    zeros = jnp.zeros(geometry.shape, dtype=jnp.float64)
    electron_temperature = (
        jnp.ones(geometry.shape, dtype=jnp.float64)
        if initialization == "field-aligned"
        else 1.0 + float(temperature_amplitude) * profile
    )
    return FciDrbEBState(
        density=1.0 + float(density_amplitude) * profile,
        phi=zeros,
        Te=electron_temperature,
        Ti=jnp.ones(geometry.shape, dtype=jnp.float64),
        Vi=zeros,
        Ve=zeros,
        vorticity=zeros,
    )


def build_local_eb_model(
    geometry: LocalFciGeometry3D,
    domain: LocalDomain3D,
    parameters: FciDrbEBRhsParameters,
    *,
    gmres_target_tolerance: float,
    gmres_acceptance_tolerance: float,
    gmres_max_iterations: int,
    gmres_restart: int = 100,
    gmres_residual_correction_steps: int = 0,
    gmres_preconditioner: str = "line-u",
    control_volume_geometry=None,
    control_volume_boundary_bc=None,
    curvature_face_coefficients_override: LocalCurvatureFaceCoefficients3D | None = None,
    implicit_current_phi_pair: bool = False,
    sheath: SheathClosure | None = None,
    sparse_rows=None,
    electromagnetic: FciEm | None = None,
) -> LocalFciDrbEBRhs:
    if gmres_restart < 1:
        raise ValueError("gmres_restart must be positive")
    if gmres_residual_correction_steps < 0:
        raise ValueError("gmres_residual_correction_steps must be non-negative")
    halo_exchange = HaloExchange3D()
    topology_filler = (
        make_default_topology_halo_filler_3d(
            angle_axis_name=domain.mesh_axis_names[1],
            radial_axis_lower_regular=True,
            radial_axis_upper_regular=False,
            fill_periodic_axes=domain.periodic_axes,
        )
        if domain.axis_regular_axes[0]
        else TopologyHaloFiller3D(
            rules=(
                LocalPeriodicTopologyRule3D(
                    fill_axes=domain.periodic_axes,
                ),
            )
        )
    )
    halo_width = geometry.layout.halo_width
    def paired_neumann_weights(axis: int, side: str) -> GhostFillWeights1D:
        """Logical-normal Neumann weights paired layer-by-layer with owners."""
        grid = (geometry.grid.x, geometry.grid.y, geometry.grid.z)[axis]
        centers = jnp.asarray(grid.centers_halo, dtype=jnp.float64)
        h = int(halo_width)
        n = int(geometry.owned_shape[axis])
        if side == "lower":
            owner = centers[h : h + h]
            ghost = centers[h - 1 :: -1][:h]
        else:
            owner = centers[h + n - h : h + n][::-1]
            ghost = centers[h + n : h + n + h]
        displacement = ghost - owner
        return GhostFillWeights1D(
            owned_weights=jnp.eye(h, dtype=jnp.float64),
            bc_weights=displacement,
        )

    dirichlet_ghost_weights = GhostFillWeights1D(
        owned_weights=-jnp.eye(halo_width, dtype=jnp.float64),
        bc_weights=jnp.full(
            (halo_width,),
            2.0,
            dtype=jnp.float64,
        ),
    )
    neumann_lower_weights = tuple(
        paired_neumann_weights(axis, "lower") for axis in range(3)
    )
    neumann_upper_weights = tuple(
        paired_neumann_weights(axis, "upper") for axis in range(3)
    )
    ghost_filler_kwargs = dict(
        dirichlet=(
            dirichlet_ghost_weights,
            dirichlet_ghost_weights,
            dirichlet_ghost_weights,
        ),
        neumann_lower=(
            *neumann_lower_weights,
        ),
        neumann_upper=(
            *neumann_upper_weights,
        ),
    )
    physical_ghost_filler = MetricAwarePhysicalGhostCellFiller3D(
        **ghost_filler_kwargs,
        geometry=geometry,
    )
    curvature_face_coefficients = (
        curvature_face_coefficients_override
        if curvature_face_coefficients_override is not None
        else build_local_curvature_face_coefficients(geometry, domain)
    )
    rhs_kwargs = dict(
        geometry=geometry,
        domain=domain,
        halo_exchange=halo_exchange,
        topology_filler=topology_filler,
        physical_ghost_filler=physical_ghost_filler,
        parameters=parameters,
        face_projectors=build_local_perp_laplacian_face_projectors(
            geometry,
            domain,
            axis_regular_axes=domain.axis_regular_axes,
        ),
        gmres_config=SolvaxGmresConfig(
            tol=float(gmres_target_tolerance),
            atol=float(gmres_target_tolerance),
            maxiter=int(gmres_max_iterations),
            restart=min(int(gmres_restart), int(gmres_max_iterations)),
            acceptance_tol=float(gmres_acceptance_tolerance),
            acceptance_atol=float(gmres_acceptance_tolerance),
            project_mean_zero=False,
            regularization_epsilon=float(
                parameters.phi_inversion_regularization
            ),
            preconditioner=gmres_preconditioner,
            residual_correction_steps=int(gmres_residual_correction_steps),
        ),
        face_bc_builder=build_face_bc_bundle,
        axis_regular_axes=domain.axis_regular_axes,
        curvature_face_coefficients=curvature_face_coefficients,
        control_volume_geometry=control_volume_geometry,
        control_volume_boundary_bc=control_volume_boundary_bc,
        implicit_current_phi_pair=bool(implicit_current_phi_pair),
        sheath=sheath,
        sparse_rows=sparse_rows,
        em=electromagnetic,
    )
    model = LocalFciDrbEBRhs(
        **rhs_kwargs,
    )
    return model


class _JittedPhaseTimer:
    """Collect ordered host timestamps emitted by one compiled advance."""

    def __init__(self, *, expected_markers: int = 8, label: str = "imex-ssp222") -> None:
        self._expected_markers = int(expected_markers)
        self._label = str(label)
        self._lock = threading.Lock()
        self._step_start: float | None = None
        self._last_marker: float | None = None
        self._operator_seconds = 0.0
        self._gmres_seconds = 0.0
        self._marker_count = 0

    def begin_step(self) -> None:
        now = time.perf_counter()
        with self._lock:
            self._step_start = now
            self._last_marker = now
            self._operator_seconds = 0.0
            self._gmres_seconds = 0.0
            self._marker_count = 0

    def mark_operator(self, *_dependencies: object) -> None:
        self._mark("operator")

    def mark_gmres(self, *_dependencies: object) -> None:
        self._mark("gmres")

    def _mark(self, phase: str) -> None:
        now = time.perf_counter()
        with self._lock:
            if self._last_marker is None:
                return
            elapsed = now - self._last_marker
            if phase == "operator":
                self._operator_seconds += elapsed
            else:
                self._gmres_seconds += elapsed
            self._last_marker = now
            self._marker_count += 1

    def finish_step(self) -> tuple[float, float]:
        with self._lock:
            if self._step_start is None:
                raise RuntimeError("phase timer was not started")
            if self._marker_count != self._expected_markers:
                raise RuntimeError(
                    f"compiled {self._label} timing markers were incomplete: "
                    f"expected {self._expected_markers}, got {self._marker_count}"
                )
            return self._operator_seconds, self._gmres_seconds


def _state_marker_dependencies(state: FciDrbEBState) -> tuple[jax.Array, ...]:
    """Return scalar dependencies that make a timing marker await every field."""

    return tuple(jnp.ravel(value)[0] for _, value in state.field_items())


IMEX_SSP222_GAMMA = 1.0 - 1.0 / np.sqrt(2.0)


def _pack_curvature_face_coefficients(
    coefficients: LocalCurvatureFaceCoefficients3D,
) -> np.ndarray:
    """Store each cell's lower/upper invariant face values as six channels."""

    packed = []
    for axis, values in enumerate(coefficients.axes):
        lower = [slice(None)] * 3
        upper = [slice(None)] * 3
        lower[axis] = slice(0, -1)
        upper[axis] = slice(1, None)
        packed.extend((values[tuple(lower)], values[tuple(upper)]))
    return np.stack([np.asarray(value) for value in packed], axis=-1)


def _unpack_curvature_face_coefficients(
    packed: jax.Array,
    layout,
) -> LocalCurvatureFaceCoefficients3D:
    """Rebuild shard-local owned-face arrays from cell-aligned channels."""

    if packed.ndim != 4 or packed.shape[-1] != 6:
        raise ValueError(
            "packed curvature coefficients must have shape (nx, ny, nz, 6)"
        )

    def unpack_face(axis: int) -> jax.Array:
        lower = packed[..., 2 * axis]
        upper = packed[..., 2 * axis + 1]
        last = [slice(None)] * 3
        last[axis] = slice(-1, None)
        return jnp.concatenate((lower, upper[tuple(last)]), axis=axis)

    return LocalCurvatureFaceCoefficients3D(
        layout=layout,
        x=unpack_face(0),
        y=unpack_face(1),
        z=unpack_face(2),
    )


def _progress_line(
    *,
    step: int,
    num_steps: int,
    simulation_time: float,
    density_min: float,
    density_max: float,
    step_seconds: float,
    operator_seconds: float | None,
    gmres_seconds: float | None,
    gmres_iterations: float,
    gmres_relative_residual: float,
    elapsed_seconds: float,
    solver_label: str = "gmres-iters(avg4)",
    conduction_iterations: float = 0.0,
) -> str:
    width = 24
    fraction = step / num_steps
    filled = min(width, int(width * fraction))
    bar = "#" * filled + "-" * (width - filled)
    eta_seconds = max(0.0, elapsed_seconds / step * (num_steps - step))
    phase_text = ""
    if operator_seconds is not None and gmres_seconds is not None:
        phase_text = (
            f" op={operator_seconds:.2f}s"
            f" gmres={gmres_seconds:.2f}s"
        )
    solver_text = (
        f"gmres-iters(avg4)={gmres_iterations:.2f}"
        if solver_label == "gmres-iters(avg4)"
        else f"{solver_label}={gmres_iterations:.2f}"
    )
    conduction_text = f"cond-iters={conduction_iterations:.1f} " if conduction_iterations else ""
    return (
        f"[{bar}] {step:5d}/{num_steps} "
        f"t={simulation_time:.6e} step={step_seconds:.2f}s"
        f"{phase_text} {solver_text} {conduction_text}"
        f"gmres-relres(max4)={gmres_relative_residual:.3e} "
        f"ETA={eta_seconds:.1f}s "
        f"n=[{density_min:.6e}, {density_max:.6e}]"
    )


def _format_state_diagnostics(
    field_names: Sequence[str],
    diagnostics: np.ndarray,
) -> str:
    """Format the static compiled state diagnostics for a host-side log line."""

    parts = []
    for name, (minimum, maximum, absolute_maximum) in zip(
        field_names,
        np.asarray(diagnostics),
        strict=True,
    ):
        parts.append(
            f"{name}[{minimum:.3e},{maximum:.3e},|.|={absolute_maximum:.3e}]"
        )
    return " ".join(parts)


def _grid_scale_line(
    prefix: str, field_names: Sequence[str], diagnostic_values: np.ndarray
) -> str:
    """Format one inspection payload (max|Ve| and wall/bulk high-pass sums)."""

    high_pass = diagnostic_values[2:].reshape(7, 2)
    return (
        f"[{prefix}] grid-scale: "
        f"max|Ve|={diagnostic_values[0]:.6e} "
        f"global_index={int(diagnostic_values[1])}; "
        + ", ".join(
            f"{name}=({values[0]:.3e},{values[1]:.3e})"
            for name, values in zip(field_names, high_pass, strict=True)
        )
        + " [wall,bulk]"
    )


def _format_phi_solver_diagnostics(
    info: object,
) -> jax.Array:
    """Pack fixed-shape phi diagnostics; slot 4 is the strict-tolerance flag."""

    first_five = jnp.stack(
        (
            jnp.asarray(info.num_steps, dtype=jnp.float64),
            jnp.asarray(info.final_residual_rel_l2, dtype=jnp.float64),
            jnp.asarray(info.failed, dtype=jnp.float64),
            jnp.asarray(info.converged, dtype=jnp.float64),
            jnp.asarray(info.strict_converged, dtype=jnp.float64),
        )
    )
    return jnp.concatenate((first_five, jnp.zeros(2, dtype=jnp.float64)))


def _fold_conduction_diagnostics(phi_info: jax.Array, infos: Sequence[object]) -> jax.Array:
    """Fold the conduction FGMRES solves into the 7-slot stage record.

    Iterations add up in slot 5; the worst relative residual, failure and
    tolerance flags join slots 1-4.
    """

    for info in infos:
        phi_info = (
            phi_info.at[1].max(info.final_residual_rel_l2)
            .at[2].max(jnp.asarray(info.failed, dtype=jnp.float64))
            .at[3].min(jnp.asarray(info.converged, dtype=jnp.float64))
            .at[4].min(jnp.asarray(info.strict_converged, dtype=jnp.float64))
            .at[5].add(jnp.asarray(info.num_steps, dtype=jnp.float64))
        )
    return phi_info


def _print_rk_stage_diagnostics(
    field_names: Sequence[str],
    rk_stage_diagnostics: np.ndarray,
) -> None:
    """Print complete stage-state and rate diagnostics for a failure path."""

    labels = (
        "current/implicit1",
        "imex-stage1/explicit1",
        "stage2-base/implicit2",
        "imex-stage2/explicit2",
        "next/weighted",
    )
    for rk_name, rk_values in zip(
        labels,
        np.asarray(rk_stage_diagnostics),
        strict=True,
    ):
        rhs_values = rk_values[:, 3]
        dominant_rhs_index = int(
            np.argmax(np.where(np.isfinite(rhs_values), rhs_values, -np.inf))
        )
        state_abs_values = rk_values[:, 2]
        state_absmax = (
            np.nanmax(state_abs_values)
            if np.any(np.isfinite(state_abs_values))
            else np.nan
        )
        report_alert(
            f"[diagnostics] {rk_name}: "
            f"state_absmax={state_absmax:.3e}, "
            f"rhs_absmax={rk_values[dominant_rhs_index, 3]:.3e} "
            f"({field_names[dominant_rhs_index]})",
        )
        for field_name, values in zip(field_names, rk_values, strict=True):
            report_alert(
                f"[diagnostics]   {field_name}: "
                f"state=[{values[0]:.3e},{values[1]:.3e}], "
                f"rhs_absmax={values[3]:.3e}",
            )


def _atomic_save_npz(path: Path, **payload: object) -> None:
    """Write an NPZ checkpoint beside ``path`` and atomically publish it."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".npz",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        np.savez_compressed(temporary_path, **payload)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def _snapshot_metric_payload(global_geometry: FciGeometry3D) -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {}
    for name in METRIC_FIELDS:
        value = getattr(global_geometry.cell_metric, name, None)
        if value is not None:
            payload[f"metric_{name}"] = np.asarray(value, dtype=np.float64)
    payload["jacobian"] = np.asarray(global_geometry.cell_metric.J, dtype=np.float64)
    payload["Bmag"] = np.asarray(global_geometry.cell_bfield.Bmag, dtype=np.float64)
    payload["B_contravariant"] = np.asarray(
        global_geometry.cell_bfield.B_contra,
        dtype=np.float64,
    )
    return payload


def _snapshot_parallel_coefficient_payload(
    state_payload: dict[str, np.ndarray],
    *,
    Bmag: np.ndarray,
    tau: float,
    mi_over_me: float,
) -> dict[str, np.ndarray]:
    """Materialize the state-dependent coefficients used by parallel EB terms.

    These arrays are derivable from a complete state, but storing them makes a
    frozen-snapshot audit self-describing and prevents an analysis driver from
    silently substituting equilibrium coefficients.
    """

    density = np.asarray(state_payload["density"], dtype=np.float64)
    Te = np.asarray(state_payload["Te"], dtype=np.float64)
    Ti = np.asarray(state_payload["Ti"], dtype=np.float64)
    Vi = np.asarray(state_payload["Vi"], dtype=np.float64)
    Ve = np.asarray(state_payload["Ve"], dtype=np.float64)
    density_safe = np.maximum(density, 1.0e-30)
    inverse_density = 1.0 / density_safe
    electron_pressure = density * Te
    return {
        "parallel_density_safe": density_safe,
        "parallel_inverse_density": inverse_density,
        "parallel_electron_pressure": electron_pressure,
        "parallel_total_pressure": electron_pressure
        + float(tau) * density * Ti,
        "parallel_current": density * (Vi - Ve),
        "parallel_density_Ve_flux": density * Ve,
        "parallel_Te_compression_multiplier": 2.0
        * Te
        * inverse_density
        / 3.0,
        "parallel_Ti_compression_multiplier": 2.0
        * Ti
        * inverse_density
        / 3.0,
        "parallel_Ve_pressure_multiplier": float(mi_over_me)
        * inverse_density,
        "parallel_vorticity_current_multiplier": np.square(
            np.asarray(Bmag, dtype=np.float64)
        )
        * inverse_density,
    }


def _load_restart_state(
    path: Path,
    *,
    resolution: tuple[int, int, int],
    frame: int,
) -> tuple[FciDrbEBState, float]:
    """Load one 3-D snapshot or one frame from a history NPZ."""

    with np.load(path, allow_pickle=False) as data:
        field_names = tuple(FciDrbEBState.__dataclass_fields__.keys())
        arrays: dict[str, np.ndarray] = {}
        selected_frame = 0
        for name in field_names:
            if name not in data:
                raise ValueError(
                    f"restart file {path} is missing required field {name!r}"
                )
            value = np.asarray(data[name])
            if value.ndim == 4:
                selected_frame = frame
                if not (-value.shape[0] <= frame < value.shape[0]):
                    raise ValueError(
                        f"restart frame {frame} is outside {name!r} history "
                        f"with {value.shape[0]} frames"
                    )
                value = value[frame]
            if tuple(value.shape) != resolution:
                raise ValueError(
                    f"restart field {name!r} has shape {value.shape}; "
                    f"expected resolution {resolution}"
                )
            arrays[name] = value.astype(np.float64, copy=False)
        if "times" in data:
            times = np.asarray(data["times"], dtype=np.float64).reshape(-1)
            if np.asarray(data[field_names[0]]).ndim == 4:
                if not (-times.size <= selected_frame < times.size):
                    raise ValueError(
                        f"restart frame {frame} is outside times with "
                        f"{times.size} entries"
                    )
                restart_time = float(times[selected_frame])
            else:
                restart_time = 0.0
        else:
            restart_time = float(np.asarray(data.get("time", 0.0)).reshape(-1)[0])
    return FciDrbEBState(**arrays), restart_time


def _load_neutral_restart(path: Path, frame: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(n_n, u_n, T_n)`` of one frame of a fluid-neutral history NPZ."""

    with np.load(path, allow_pickle=False) as data:
        names = ("neutral_density", "neutral_velocity", "neutral_temperature")
        missing = [name for name in names if name not in data]
        if missing:
            raise ValueError(f"restart file {path} has no fluid neutral fields {missing}")
        return tuple(np.asarray(data[name])[frame] for name in names)


def _restart_step_offset(path: Path) -> int:
    """Return the global step stored in a snapshot/checkpoint, else 0.

    Restarted runs number their steps from this offset so that periodic
    checkpoints keep global step labels and cannot overwrite the checkpoint
    the run restarted from.  History files carry no step and give 0.
    """

    with np.load(path, allow_pickle=False) as data:
        if "step" not in data:
            return 0
        step = np.asarray(data["step"])
        return int(step.reshape(-1)[0]) if step.size == 1 else 0


def _format_snapshot_time(value: float) -> str:
    return f"{value:.12e}".replace("+", "p").replace("-", "m").replace(".", "d")



def _solves_stage_2_phi(sheath: SheathClosure | None) -> bool:
    """Whether IMEX stage 2 solves phi for its base before the implicit stage.

    Only the sheath-current wall linearises about that potential; for every
    other wall implicit(stage_2_base) re-solves phi from the same right-hand
    side, and nothing else reads the base potential, so the solve is skipped.
    """
    return sheath is not None and sheath.potential == "current"


def run_full_eb(
    initial_state: FciDrbEBState,
    *,
    global_geometry: FciGeometry3D,
    cell_positions: np.ndarray,
    nfp: int,
    sharded_geometry: ShardedFciGeometry3D,
    mesh: Mesh,
    parameters: FciDrbEBRhsParameters,
    gmres_target_tolerance: float,
    gmres_acceptance_tolerance: float,
    gmres_max_iterations: int,
    gmres_restart: int = 100,
    gmres_residual_correction_steps: int = 0,
    gmres_preconditioner: str = "line-u",
    time_integrator: str = "imex-ssp222",
    advance_execution: str = "compiled",
    num_steps: int,
    timestep: float,
    start_time: float,
    output_path: Path,
    save_every: int,
    phase_timing: bool = True,
    diagnostic_every: int = 0,
    checkpoint_every: int = 0,
    snapshot_times: tuple[float, ...] = (),
    snapshot_dir: Path | None = None,
    run_metadata: dict[str, object] | None = None,
    reconstruct_initial_phi: bool = True,
    start_step: int = 0,
    parallel_operator_scheme: str = "fci",
    control_volume_descriptor=None,
    control_volume_fields_host=None,
    control_volume_boundary_bc=None,
    control_volume_assembler=None,
    control_volume_field_count: int = RLP_PACKED_FIELD_COUNT,
    owner_host_geometry=None,
    history_dtype: str = "float32",
    implicit_current_phi_pair: bool = False,
    sheath: SheathClosure | None = None,
    neutrals: fci_neutrals.NeutralParameters | None = None,
    neutral_initial_density: float = 0.0,
    neutral_initial_decay_length: float = 0.0,
    neutral_restart: tuple | None = None,
    recycling: fci_neutrals.RecyclingParameters | None = None,
    electromagnetic: FciEm | None = None,
    say: Callable[[str], None] = console_status,
) -> FciDrbEBState:
    """Advance the global EB state.

    With ``electromagnetic`` the ``Ve`` slot of the advanced state is the canonical electron momentum
    ``Ve - (mi/me) A`` (``LocalFciDrbEBRhs.em_physical``); histories, snapshots and the return value hold the
    physical ``Ve`` and ``apar``.

    With ``neutrals`` the fluid neutrals (n_n, u_n, T_n) are advanced after every
    IMEX step (operator split, ``native/fci_neutral_fluid.py``) and its reaction
    sources are applied to (n, Vi, Te, Ti) through the volumetric source hook.
    """

    say = primary_status(say)
    terminal = isinstance(say, ConsoleStatus) and say.is_terminal()
    shard_counts = tuple(int(value) for value in sharded_geometry.shard_counts)
    if shard_counts[0] != 1 or shard_counts[1] != 1:
        raise ValueError(
            "run_full_eb supports eta-only decomposition; radial and "
            "poloidal shard counts must both be one"
        )

    solver_space = (
        "owner-grid-RLP" if control_volume_descriptor is not None else "full-grid"
    )
    if control_volume_descriptor is not None and control_volume_assembler is None:
        raise ValueError(
            "control_volume_assembler is required with a control-volume descriptor"
        )
    if int(control_volume_field_count) < 1:
        raise ValueError("control_volume_field_count must be positive")
    if time_integrator != "imex-ssp222":
        raise ValueError("time_integrator must be 'imex-ssp222'")
    if advance_execution not in ("compiled", "staged-compiled", "eager"):
        raise ValueError(
            "advance_execution must be 'compiled', 'staged-compiled', or 'eager'"
        )
    if recycling is not None and (sheath is None or neutrals is None):
        raise ValueError("recycling requires the sheath wall closure and neutrals")
    if history_dtype not in ("float32", "float64"):
        raise ValueError("history_dtype must be 'float32' or 'float64'")
    history_numpy_dtype = (
        np.float32 if history_dtype == "float32" else np.float64
    )
    if gmres_restart < 1:
        raise ValueError("gmres_restart must be positive")
    if int(checkpoint_every) < 0:
        raise ValueError("checkpoint_every must be nonnegative")
    if parallel_operator_scheme != "fci":
        raise ValueError("parallel_operator_scheme must be 'fci'")
    if not sharded_geometry.domain.axis_regular_axes[0]:
        raise ValueError(
            "the FCI parallel operator requires toroidal topology"
        )
    if not sharded_geometry.maps_valid or sharded_geometry.map_fields is None:
        raise ValueError(
            "the FCI parallel operator requires valid sharded FCI maps"
        )

    domain = sharded_geometry.domain
    spatial_spec = P("x", "y", "z")
    geometry_spec = P("x", "y", "z", None)
    replicated_spec = P()
    state_spec = initial_state.map_fields(lambda _value: spatial_spec)
    state_sharding = NamedSharding(mesh, spatial_spec)
    geometry_sharding = NamedSharding(mesh, geometry_spec)
    state = initial_state.map_fields(
        lambda value: jax.device_put(
            np.asarray(value, dtype=np.float64),
            state_sharding,
        )
    )

    em_view: list = []  # [kernel] once the electromagnetic kernels exist: canonical -> physical state

    def materialized_state(current_state: FciDrbEBState) -> FciDrbEBState:
        if em_view:
            current_state = em_view[0](current_state)[0]
        if owner_host_geometry is None:
            return current_state
        return _materialize_owner_state(current_state, owner_host_geometry)

    def materialized_owner_array(array) -> np.ndarray:
        value = np.asarray(array, dtype=np.float64)
        if owner_host_geometry is None:
            return value
        owner_index = np.asarray(owner_host_geometry.topology.owner_index, dtype=np.int32)
        return value[tuple(np.moveaxis(owner_index, -1, 0))]

    geometry_field_count = int(sharded_geometry.cell_fields.shape[-1])
    curvature_face_field_count = 0
    cell_fields_host = np.asarray(
        sharded_geometry.cell_fields, dtype=np.float64
    )
    say(
        "[simulation] precomputing invariant full-torus curvature face "
        "coefficients",
    )
    curvature_precompute_start = time.perf_counter()
    host_sharded_geometry = _one_device_geometry(global_geometry, sharded_geometry)
    host_local_geometry = assemble_single_device_local_fci_geometry(
        host_sharded_geometry
    )
    host_domain = replace(
        host_sharded_geometry.domain,
        mesh_axis_names=(None, None, None),
    )
    # Do not run this sizeable JAX geometry calculation primitive by primitive
    # in eager mode. It is an invariant setup kernel reused by every RHS stage.
    curvature_face_setup = jax.jit(
        lambda: build_local_curvature_face_coefficients(
            host_local_geometry,
            host_domain,
        ).axes
    )
    curvature_face_axes = curvature_face_setup()
    jax.block_until_ready(curvature_face_axes)
    host_curvature_faces = LocalCurvatureFaceCoefficients3D(
        layout=host_local_geometry.layout,
        x=curvature_face_axes[0],
        y=curvature_face_axes[1],
        z=curvature_face_axes[2],
    )
    curvature_face_fields_host = _pack_curvature_face_coefficients(
        host_curvature_faces
    )
    curvature_face_field_count = int(curvature_face_fields_host.shape[-1])
    cell_fields_host = np.concatenate(
        (cell_fields_host, curvature_face_fields_host), axis=-1
    )
    say(
        "[simulation] invariant curvature face coefficients packed into "
        f"{curvature_face_field_count} shard-local channels in "
        f"{time.perf_counter() - curvature_precompute_start:.3f} s",
    )
    sparse_rows_widths = None
    if implicit_current_phi_pair and int(np.prod(sharded_geometry.shard_counts)) == 1:
        pair_start = time.perf_counter()
        host_model = build_local_eb_model(
            host_local_geometry, host_domain, parameters,
            gmres_target_tolerance=float(gmres_target_tolerance),
            gmres_acceptance_tolerance=float(gmres_acceptance_tolerance),
            gmres_max_iterations=int(gmres_max_iterations), gmres_restart=int(gmres_restart),
            gmres_residual_correction_steps=int(gmres_residual_correction_steps),
            gmres_preconditioner=gmres_preconditioner,
            control_volume_geometry=(
                None if control_volume_descriptor is None else control_volume_assembler(
                    control_volume_descriptor, jnp.asarray(control_volume_fields_host), host_local_geometry
                )
            ),
            control_volume_boundary_bc=control_volume_boundary_bc,
            curvature_face_coefficients_override=host_curvature_faces,
            implicit_current_phi_pair=True, sheath=sheath,
        )
        try:  # the probing is a one-off and sees round-off noise on a GPU: use the CPU when there is one
            probe_device = jax.devices("cpu")[0]
        except RuntimeError:
            probe_device = jax.devices()[0]
        with jax.default_device(probe_device):
            packed = host_model.assemble_rows(initial_state)
        if packed is not None:
            cell_fields_host = np.concatenate((cell_fields_host, packed[0]), axis=-1)
            sparse_rows_widths = packed[1]
        say(
            "[simulation] parallel pairs and -L_perp as sparse rows: "
            + (f"widths {sparse_rows_widths}" if packed is not None else "not representable, matrix-free")
            + f" in {time.perf_counter() - pair_start:.3f} s",
        )
    cell_fields = jax.device_put(cell_fields_host, geometry_sharding)
    map_fields_host = (
        np.asarray(sharded_geometry.map_fields, dtype=np.float64)
        if sharded_geometry.map_fields is not None
        else np.zeros(
            sharded_geometry.global_shape + (len(FCI_MAP_FIELDS),),
            dtype=np.float64,
        )
    )
    map_fields = jax.device_put(map_fields_host, geometry_sharding)
    if control_volume_descriptor is None:
        control_volume_fields_host = np.zeros(
            sharded_geometry.global_shape + (int(control_volume_field_count),),
            dtype=np.float64,
        )
    elif control_volume_fields_host is None:
        raise ValueError(
            "control_volume_fields_host is required with an RLP descriptor"
        )
    control_volume_fields = jax.device_put(
        np.asarray(control_volume_fields_host, dtype=np.float64),
        geometry_sharding,
    )

    def diagnostic_state(current_state: FciDrbEBState, local_control_volume_geometry) -> FciDrbEBState:
        if local_control_volume_geometry is None:
            return current_state
        cells = local_control_volume_geometry.cells
        scalar = lambda value: expand_local_control_volume_owner_field(value, cells)
        return current_state.replace(
            density=scalar(current_state.density), phi=scalar(current_state.phi),
            Te=scalar(current_state.Te), Ti=scalar(current_state.Ti),
            Vi=scalar(current_state.Vi), Ve=scalar(current_state.Ve),
            vorticity=scalar(current_state.vorticity),
        )

    shard_count = int(np.prod(sharded_geometry.shard_counts))
    try:
        jax.devices("cpu")
    except RuntimeError:  # JAX_PLATFORMS=cuda: the ordered host markers need a CPU device
        phase_timing = False
    if phase_timing and advance_execution == "eager":
        say(
            "[simulation] operator/GMRES host-callback timing disabled for "
            "eager advancement; total step timing remains enabled",
        )
        phase_timing = False
    if phase_timing and shard_count > 1:
        say(
            "[simulation] operator/GMRES host-callback timing disabled for "
            "multi-device shard_map; total step timing remains enabled",
        )
        phase_timing = False

    def unpack_local_curvature_face_coefficients(
        cell_fields_owned: jax.Array,
        layout,
    ) -> LocalCurvatureFaceCoefficients3D:
        packed = cell_fields_owned[
            ...,
            geometry_field_count : geometry_field_count
            + curvature_face_field_count,
        ]
        return _unpack_curvature_face_coefficients(
            packed,
            layout,
        )

    def build_local_model(
        cell_fields_owned: jax.Array,
        map_fields_owned: jax.Array,
        control_volume_fields_owned: jax.Array,
    ) -> LocalFciDrbEBRhs:
        geometry_fields_owned = cell_fields_owned[..., :geometry_field_count]
        local_geometry = assemble_local_fci_geometry(
            sharded_geometry,
            geometry_fields_owned,
            map_fields_owned,
        )
        local_curvature_face_coefficients = (
            unpack_local_curvature_face_coefficients(
                cell_fields_owned,
                local_geometry.layout,
            )
        )
        sparse_rows = None
        if sparse_rows_widths is not None:
            channels = cell_fields_owned[..., geometry_field_count + curvature_face_field_count :]
            matrices, start = [], 0
            for width in sparse_rows_widths:
                matrices.append((
                    channels[..., start : start + width].reshape(-1, width).astype(jnp.int32),
                    channels[..., start + width : start + 2 * width].reshape(-1, width),
                ))
                start += 2 * width
            sparse_rows = tuple(matrices)
        local_control_volume_geometry = (
            None
            if control_volume_descriptor is None
            else control_volume_assembler(
                control_volume_descriptor,
                control_volume_fields_owned,
                local_geometry,
            )
        )
        return build_local_eb_model(
            local_geometry,
            domain,
            parameters,
            gmres_target_tolerance=float(gmres_target_tolerance),
            gmres_acceptance_tolerance=float(gmres_acceptance_tolerance),
            gmres_max_iterations=int(gmres_max_iterations),
            gmres_restart=int(gmres_restart),
            gmres_residual_correction_steps=int(
                gmres_residual_correction_steps
            ),
            gmres_preconditioner=gmres_preconditioner,
            control_volume_geometry=local_control_volume_geometry,
            control_volume_boundary_bc=control_volume_boundary_bc,
            curvature_face_coefficients_override=(
                local_curvature_face_coefficients
            ),
            implicit_current_phi_pair=implicit_current_phi_pair,
            sheath=sheath,
            sparse_rows=sparse_rows,
            electromagnetic=electromagnetic,
        )

    phi_start = time.perf_counter()
    say(
        "[simulation] compiling and "
        + ("reconstructing" if reconstruct_initial_phi else "reusing")
        + " initial sharded phi",
    )

    def reconstruct_initial_phi_kernel(
        local_state: FciDrbEBState,
        cell_fields_owned: jax.Array,
        map_fields_owned: jax.Array,
        control_volume_fields_owned: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        phi, info = build_local_model(
            cell_fields_owned,
            map_fields_owned,
            control_volume_fields_owned,
        ).reconstruct_phi(local_state, return_diagnostics=True)
        return phi, info.num_steps

    reconstruct_phi_sharded = jax.shard_map(
        reconstruct_initial_phi_kernel,
        mesh=mesh,
        in_specs=(
            state_spec,
            geometry_spec,
            geometry_spec,
            geometry_spec,
        ),
        out_specs=(spatial_spec, replicated_spec),
        check_vma=False,
    )
    reconstruct_phi = _jit(reconstruct_phi_sharded)
    if reconstruct_initial_phi:
        initial_phi, initial_phi_iterations = reconstruct_phi(
            state,
            cell_fields,
            map_fields,
            control_volume_fields,
        )
        jax.block_until_ready((initial_phi, initial_phi_iterations))
        state = state.replace(phi=initial_phi)
        initial_phi_iteration_text = (
            f"GMRES iterations={int(np.asarray(initial_phi_iterations))}"
        )
    else:
        jax.block_until_ready(state)
        initial_phi_iteration_text = "GMRES reconstruction skipped"
    if electromagnetic is not None:
        def em_kernel(function, out_specs):
            def kernel(local_state, cell_fields_owned, map_fields_owned, control_volume_fields_owned):
                model = build_local_model(cell_fields_owned, map_fields_owned, control_volume_fields_owned)
                return function(model, local_state)

            mapped = jax.jit(jax.shard_map(
                kernel, mesh=mesh, in_specs=(state_spec,) + (geometry_spec,) * 3,
                out_specs=out_specs, check_vma=False,
            ))
            return lambda local_state: mapped(local_state, cell_fields, map_fields, control_volume_fields)

        def physical_view(model, local_state):
            physical, with_apar = model.em_physical(local_state)
            energies = with_apar.em_energies(physical)
            for axis_name in ("x", "y", "z"):
                energies = jax.lax.psum(energies, axis_name)
            return physical, with_apar.apar, energies

        state = em_kernel(lambda model, local_state: model.em_canonical(local_state), state_spec)(state)
        em_view.append(em_kernel(physical_view, (state_spec, spatial_spec, replicated_spec)))
    say(
        f"[simulation] initial sharded phi ready in "
        f"{time.perf_counter() - phi_start:.3f} s; "
        f"{initial_phi_iteration_text}",
    )

    solve_stage_2_phi = _solves_stage_2_phi(sheath)
    phi_solve_count = 3 + solve_stage_2_phi

    phase_timer = (
        _JittedPhaseTimer(
            expected_markers=phi_solve_count + 2,
            label=time_integrator,
        )
        if phase_timing
        else None
    )
    operator_marker = None if phase_timer is None else phase_timer.mark_operator
    gmres_marker = None if phase_timer is None else phase_timer.mark_gmres
    dt = jnp.asarray(float(timestep), dtype=jnp.float64)

    def mark_operator(rhs: FciDrbEBState) -> None:
        if operator_marker is not None:
            jax.debug.callback(
                operator_marker,
                *_state_marker_dependencies(rhs),
                ordered=True,
            )

    def reconstruct_stage_phi(
        stage_state: FciDrbEBState,
        model: LocalFciDrbEBRhs,
    ) -> tuple[jax.Array, jax.Array]:
        with jax.named_scope("gmres"):
            phi, info = model.reconstruct_phi(
                stage_state,
                return_diagnostics=True,
            )
        if gmres_marker is not None:
            jax.debug.callback(
                gmres_marker,
                jnp.ravel(phi)[0],
                ordered=True,
            )
        diagnostics = _format_phi_solver_diagnostics(info)
        return phi, diagnostics

    def mark_pair_solve_phi(phi: jax.Array) -> None:
        """Record the same ordered gmres host marker ``reconstruct_stage_phi``
        would have recorded, for the coupled current/phi pair solve.

        ``_JittedPhaseTimer`` expects a fixed number of ordered markers per
        compiled step; the implicit current/phi pair path replaces
        ``reconstruct_stage_phi`` (which records its own marker) with
        ``solve_implicit_current_phi_pair`` (which does not), so the marker
        must be recorded explicitly here to keep the count matched.
        """
        if gmres_marker is not None:
            jax.debug.callback(
                gmres_marker,
                jnp.ravel(phi)[0],
                ordered=True,
            )

    def evaluate_operators(
        stage_state: FciDrbEBState,
        model: LocalFciDrbEBRhs,
        short_leg_selection_dt: jax.Array,
    ) -> FciDrbEBState:
        if model.em is not None:
            stage_state, model = model.em_physical(stage_state)
        with jax.named_scope("operators"):
            rhs = model.evaluate_stage(
                stage_state,
                phi_owned=stage_state.phi,
                short_leg_selection_dt=short_leg_selection_dt,
            )
        rhs = model.project_galerkin_state(rhs)
        mark_operator(rhs)
        return rhs

    def implicit_solve(
        base: FciDrbEBState,
        model: LocalFciDrbEBRhs,
        solve_dt: jax.Array,
        selection_dt: jax.Array,
    ):
        """One complete short-wall implicit stage plus its phi (or pair) solve.

        Returns the stage state, its implicit increment and the packed phi
        solver diagnostics.
        """

        canonical_ve = base.Ve
        if model.em is not None:
            base, model = model.em_physical(base)

        def canonical(stage, increment):
            return stage if model.em is None else stage.replace(Ve=canonical_ve + increment.Ve)

        # Conduction first, from the stage-start state (kappa frozen there): the
        # wall legs then remove the energy that conduction has delivered.
        conducted, conduction_increment, conduction_infos = base, None, ()
        if model.parallel_conduction:
            with jax.named_scope("gmres"):
                conducted, conduction_increment, conduction_infos = (
                    model.solve_implicit_parallel_conduction(base, solve_dt=solve_dt)
                )
        updated, increment, _info = model.apply_short_leg_implicit_material_step(
            conducted,
            solve_dt=solve_dt,
            selection_dt=selection_dt,
            phi_owned=base.phi,
            return_increment=True,
        )
        if conduction_increment is not None:
            increment = increment.axpy(conduction_increment, scale=1.0)
        if model.implicit_current_phi_pair:
            with jax.named_scope("gmres"):
                stage, pair_increment, pair_solver_info = (
                    model.solve_implicit_current_phi_pair(updated, solve_dt=solve_dt)
                )
            mark_pair_solve_phi(stage.phi)
            phi_info = _format_phi_solver_diagnostics(pair_solver_info)
            increment = increment.axpy(pair_increment, scale=1.0)
            return canonical(stage, increment), increment, _fold_conduction_diagnostics(
                phi_info, conduction_infos
            )
        stage_phi, phi_info = reconstruct_stage_phi(updated, model)
        return canonical(updated.replace(phi=stage_phi), increment), increment, _fold_conduction_diagnostics(
            phi_info, conduction_infos
        )

    def ssp222_stages(current, implicit, explicit, solve_phi, step_dt):
        """IMEX-SSP222 stage algebra shared by every advance_execution mode.

        ``implicit(base, gamma_dt)``, ``explicit(stage)`` and
        ``solve_phi(state)`` are either in-kernel model calls (compiled and
        eager) or separately compiled shard_map kernels (staged-compiled).
        Returns the stage states, stage rates and phi diagnostics consumed by
        ``finalize_advance``.
        """

        gamma_dt = jnp.asarray(IMEX_SSP222_GAMMA, dtype=jnp.float64) * step_dt
        # The persisted current state already carries its consistent algebraic
        # potential.  Solve the complete selected-wall residual before the
        # first explicit evaluation, not after a finished timestep.
        stage_1, increment_1, gmres_info_1 = implicit(current, gamma_dt)
        implicit_1 = increment_1.map_fields(lambda value: value / gamma_dt)
        explicit_1 = explicit(stage_1)
        stage_2_base = current.axpy(explicit_1, scale=step_dt).axpy(
            implicit_1,
            scale=(1.0 - 2.0 * IMEX_SSP222_GAMMA) * step_dt,
        )
        base_infos = ()
        if solve_stage_2_phi:
            stage_2_base_phi, gmres_info_2_base = solve_phi(stage_2_base)
            stage_2_base = stage_2_base.replace(phi=stage_2_base_phi)
            base_infos = (gmres_info_2_base,)
        stage_2, increment_2, gmres_info_2 = implicit(stage_2_base, gamma_dt)
        implicit_2 = increment_2.map_fields(lambda value: value / gamma_dt)
        explicit_2 = explicit(stage_2)
        weighted_rate = explicit_1.axpy(explicit_2, scale=1.0).axpy(
            implicit_1, scale=1.0
        ).axpy(implicit_2, scale=1.0).map_fields(lambda value: 0.5 * value)
        next_state = current.axpy(weighted_rate, scale=step_dt)
        next_phi, gmres_info_next = solve_phi(next_state)
        next_state = next_state.replace(phi=next_phi)
        return (
            (current, stage_1, stage_2_base, stage_2, next_state),
            (implicit_1, explicit_1, implicit_2, explicit_2, weighted_rate),
            (gmres_info_1, *base_infos, gmres_info_2, gmres_info_next),
        )

    def finalize_advance(
        model: LocalFciDrbEBRhs,
        stage_states: tuple[FciDrbEBState, ...],
        stage_rates: tuple[FciDrbEBState, ...],
        gmres_infos: tuple[jax.Array, ...],
    ):
        """Build the fixed-shape step diagnostics; the last stage is the new state.

        Each reduction is local to the shard first and then made global over
        all three shard_map mesh axes.
        """

        gmres_stage_diagnostics = jnp.stack(gmres_infos, axis=0)
        gmres_iterations = jnp.mean(gmres_stage_diagnostics[:, 0])

        def reduce_fields(states, reducer):
            return jnp.stack(tuple(
                jnp.stack(tuple(reducer(value) for _, value in stage.field_items()))
                for stage in states
            ))

        def abs_max(value):
            return jnp.max(jnp.abs(value))

        diagnostic_states = tuple(
            diagnostic_state(stage, model.control_volume_geometry)
            for stage in stage_states
        )
        state_mins = reduce_fields(diagnostic_states, jnp.min)
        state_maxs = reduce_fields(diagnostic_states, jnp.max)
        state_abs_maxs = reduce_fields(diagnostic_states, abs_max)
        rhs_abs_maxs = reduce_fields(stage_rates, abs_max)
        # pmin/pmax have no JVP rule; the diagnostics are not on the gradient tape.
        state_mins, state_maxs, state_abs_maxs, rhs_abs_maxs = jax.lax.stop_gradient(
            (state_mins, state_maxs, state_abs_maxs, rhs_abs_maxs)
        )
        for mesh_axis_name in ("x", "y", "z"):
            state_mins = jax.lax.pmin(state_mins, mesh_axis_name)
            state_maxs = jax.lax.pmax(state_maxs, mesh_axis_name)
            state_abs_maxs = jax.lax.pmax(state_abs_maxs, mesh_axis_name)
            rhs_abs_maxs = jax.lax.pmax(rhs_abs_maxs, mesh_axis_name)
        stage_diagnostics = jnp.stack(
            (state_mins, state_maxs, state_abs_maxs, rhs_abs_maxs), axis=-1
        )
        # min/max are exact, so the new-state rows equal a separate reduction.
        diagnostics = jnp.stack(
            (state_mins[-1], state_maxs[-1], state_abs_maxs[-1]), axis=1
        )
        _, explicit_1, _, explicit_2, _ = stage_rates
        step_ledger = model.wall_step_check(
            (stage_states[0], stage_states[2]), (stage_states[1], stage_states[3]),
            (explicit_1, explicit_2), IMEX_SSP222_GAMMA * dt,
        )
        for mesh_axis_name in ("x", "y", "z"):
            step_ledger = jax.lax.psum(step_ledger, mesh_axis_name)
        outputs = (
            stage_states[-1],
            diagnostics,
            gmres_iterations,
            gmres_stage_diagnostics,
            stage_diagnostics,
            step_ledger,
        )
        if recycling is not None:
            # Owner-space applied wall loss rate of this step: the implicit
            # density row is the wall flux alone.
            implicit_1, _, implicit_2, _, _ = stage_rates
            outputs = outputs + (-0.5 * (implicit_1.density + implicit_2.density),)
        return outputs

    def full_imex_advance(
        current: FciDrbEBState,
        cell_fields_owned: jax.Array,
        map_fields_owned: jax.Array,
        control_volume_fields_owned: jax.Array,
        current_time: jax.Array,
    ):
        """Advance with the complete short-wall residual at every IMEX stage."""

        del current_time
        model = build_local_model(
            cell_fields_owned,
            map_fields_owned,
            control_volume_fields_owned,
        )
        return finalize_advance(
            model,
            *ssp222_stages(
                current,
                lambda base, gamma_dt: implicit_solve(
                    base, model, solve_dt=gamma_dt, selection_dt=dt
                ),
                lambda stage: evaluate_operators(
                    stage, model, short_leg_selection_dt=dt
                ),
                lambda state: reconstruct_stage_phi(state, model),
                dt,
            ),
        )
    stage_description = (
        "2 explicit operator stages, 2 complete short-wall solves, "
        f"{phi_solve_count} SOLVAX FGMRES solves"
    )
    advance_action = (
        "lowering shard-local geometry and compiling one complete"
        if advance_execution == "compiled"
        else (
            "compiling reusable staged"
            if advance_execution == "staged-compiled"
            else "running without the outer jax.jit compiled advance for the"
        )
    )
    say(
        f"[simulation] {advance_action} shard_map {time_integrator} advance "
        f"({stage_description})",
    )
    if phase_timing:
        say(
            "[simulation] phase timing enabled; ordered host markers create "
            "a distinct instrumented executable and add runtime overhead, "
            "but the executable is reused for every step in this run",
    )
    compile_start = time.perf_counter()
    advance_out_specs = (
        state_spec,
        replicated_spec,
        replicated_spec,
        replicated_spec,
        replicated_spec,
        replicated_spec,
    ) + ((spatial_spec,) if recycling is not None else ())
    sharded_advance = jax.shard_map(
        full_imex_advance,
        mesh=mesh,
        in_specs=(
            state_spec,
            geometry_spec,
            geometry_spec,
            geometry_spec,
            replicated_spec,
        ),
        out_specs=advance_out_specs,
        check_vma=False,
    )
    if advance_execution == "compiled":
        compiled_advance = _jit(sharded_advance).lower(
            state,
            cell_fields,
            map_fields,
            control_volume_fields,
            jnp.asarray(start_time, dtype=jnp.float64),
        ).compile()
        say(
            f"[simulation] compiled sharded {time_integrator} advance in "
            f"{time.perf_counter() - compile_start:.3f} s",
        )
    elif advance_execution == "eager":
        compiled_advance = sharded_advance
        say(
            "[simulation] eager advance ready; outer jax.jit compilation "
            "disabled",
        )
    else:
        # The staged path compiles each reusable kernel once, then runs the
        # same SSP222 algebra with device-side array operations between
        # kernel calls.
        def with_model(kernel):
            def wrapped(
                local_state,
                cell_fields_owned,
                map_fields_owned,
                control_volume_fields_owned,
                *scalars,
            ):
                model = build_local_model(
                    cell_fields_owned,
                    map_fields_owned,
                    control_volume_fields_owned,
                )
                return kernel(local_state, model, *scalars)

            return wrapped

        def staged_kernel(kernel, scalar_count, out_specs):
            return jax.shard_map(
                with_model(kernel),
                mesh=mesh,
                in_specs=(state_spec,) + (geometry_spec,) * 3
                + (replicated_spec,) * scalar_count,
                out_specs=out_specs,
                check_vma=False,
            )

        staged_implicit_sharded = staged_kernel(
            implicit_solve, 2, (state_spec, state_spec, replicated_spec)
        )
        staged_explicit_sharded = staged_kernel(evaluate_operators, 1, state_spec)
        staged_phi_sharded = staged_kernel(
            reconstruct_stage_phi, 0, (spatial_spec, replicated_spec)
        )
        staged_finalize_sharded = jax.shard_map(
            lambda states, rates, infos, *fields: finalize_advance(
                build_local_model(*fields), states, rates, infos
            ),
            mesh=mesh,
            in_specs=(
                (state_spec,) * 5,
                (state_spec,) * 5,
                (replicated_spec,) * phi_solve_count,
            ) + (geometry_spec,) * 3,
            out_specs=advance_out_specs,
            check_vma=False,
        )

        def compile_staged_kernel(label: str, sharded_kernel, *example_args):
            """Compile one staged kernel and report lowering/cache separately."""

            lower_start = time.perf_counter()
            lowered = _jit(sharded_kernel).lower(*example_args)
            lower_seconds = time.perf_counter() - lower_start
            compile_start = time.perf_counter()
            executable = lowered.compile()
            compile_seconds = time.perf_counter() - compile_start
            say(
                f"[simulation] staged kernel {label}: lowering="
                f"{lower_seconds:.3f} s, compile/cache="
                f"{compile_seconds:.3f} s",
            )
            return executable

        staged_compile_start = time.perf_counter()
        geometry_args = (cell_fields, map_fields, control_volume_fields)
        staged_implicit = compile_staged_kernel(
            "implicit+phi",
            staged_implicit_sharded,
            state,
            *geometry_args,
            jnp.asarray(
                IMEX_SSP222_GAMMA * float(timestep), dtype=jnp.float64
            ),
            jnp.asarray(float(timestep), dtype=jnp.float64),
        )
        staged_explicit = compile_staged_kernel(
            "explicit-rhs",
            staged_explicit_sharded,
            state,
            *geometry_args,
            jnp.asarray(float(timestep), dtype=jnp.float64),
        )
        staged_phi = compile_staged_kernel(
            "standalone-phi",
            staged_phi_sharded,
            state,
            *geometry_args,
        )
        zero_info = jnp.zeros((7,), dtype=jnp.float64)
        staged_finalize = compile_staged_kernel(
            "stage-diagnostics",
            staged_finalize_sharded,
            (state,) * 5,
            (state,) * 5,
            (zero_info,) * phi_solve_count,
            *geometry_args,
        )
        say(
            "[simulation] compiled staged IMEX kernels (implicit+phi, "
            "explicit, phi, diagnostics) in "
            f"{time.perf_counter() - staged_compile_start:.3f} s",
        )

        def staged_execute_advance(current, *advance_args):
            fields = advance_args[:3]
            dt_dynamic = jnp.asarray(float(timestep), dtype=jnp.float64)
            return staged_finalize(
                *ssp222_stages(
                    current,
                    lambda base, gamma_dt: staged_implicit(
                        base, *fields, gamma_dt, dt_dynamic
                    ),
                    lambda stage: staged_explicit(stage, *fields, dt_dynamic),
                    lambda state: staged_phi(state, *fields),
                    dt_dynamic,
                ),
                *fields,
            )

        compiled_advance = staged_execute_advance

    # Periodic checkpoints can be state-only.  Do not force compilation of
    # the comparatively expensive spatial inspection path unless diagnostics
    # or explicitly scheduled diagnostic snapshots already require it.
    wall_term_count = 4
    inspection_enabled = bool(diagnostic_every > 0 or snapshot_times)
    inspection = None
    if inspection_enabled:
        wall_spec = P(None, None, "x", "y", "z")
        owned_shape = tuple(int(value) for value in domain.layout.owned_shape)
        global_shape = tuple(int(value) for value in sharded_geometry.global_shape)
        halo_width = int(domain.layout.halo_width)
        def inspect_state(
            local_state: FciDrbEBState,
            cell_fields_owned: jax.Array,
            map_fields_owned: jax.Array,
            control_volume_fields_owned: jax.Array,
        ):
            model = build_local_model(
                cell_fields_owned,
                map_fields_owned,
                control_volume_fields_owned,
            )
            polarization_residual = model.polarization_residual(
                local_state,
                phi_owned=local_state.phi,
            )
            diagnostic_local_state = diagnostic_state(local_state, model.control_volume_geometry)
            face_bc = model._face_bcs(local_state)
            state_halo = prepare_local_fci_drb_eb_state(
                diagnostic_local_state,
                domain,
                face_bc=face_bc,
                halo_exchange=model.halo_exchange,
                topology_filler=model.topology_filler,
                physical_ghost_filler=model.physical_ghost_filler,
            )

            local_ve = jnp.abs(diagnostic_local_state.Ve)
            local_max = jnp.max(local_ve)
            local_flat = jnp.argmax(local_ve)
            local_coords = jnp.unravel_index(local_flat, owned_shape)
            shard_indices = tuple(
                jax.lax.axis_index(axis_name) for axis_name in ("x", "y", "z")
            )
            global_coords = tuple(
                local_coords[axis]
                + shard_indices[axis] * owned_shape[axis]
                for axis in range(3)
            )
            local_linear = (
                global_coords[0] * global_shape[1] * global_shape[2]
                + global_coords[1] * global_shape[2]
                + global_coords[2]
            )
            global_max = jax.lax.pmax(local_max, ("x", "y", "z"))
            candidate = jnp.where(
                local_max == global_max,
                local_linear,
                jnp.asarray(np.prod(global_shape), dtype=jnp.int64),
            )
            global_index = jax.lax.pmin(candidate, ("x", "y", "z"))

            global_coordinates = tuple(
                jnp.arange(owned_shape[axis], dtype=jnp.int64)
                + shard_indices[axis] * owned_shape[axis]
                for axis in range(3)
            )
            # Mark only cells adjacent to runtime physical sides.  The
            # runtime predicates are SPMD-safe scalar JAX values: on a
            # toroidal mesh this selects only the physical outer radial side,
            # while the axis and periodic theta/eta seams remain bulk.
            wall_masks = jnp.zeros(owned_shape, dtype=bool)
            for axis in range(3):
                coordinate_shape = [1, 1, 1]
                coordinate_shape[axis] = owned_shape[axis]
                coordinates = global_coordinates[axis].reshape(coordinate_shape)
                lower_physical = jnp.asarray(
                    domain.runtime_has_physical_lower(axis),
                    dtype=bool,
                )
                upper_physical = jnp.asarray(
                    domain.runtime_has_physical_upper(axis),
                    dtype=bool,
                )
                side_mask = (
                    (coordinates < wall_term_count) & lower_physical
                ) | (
                    (coordinates >= global_shape[axis] - wall_term_count)
                    & upper_physical
                )
                wall_masks = wall_masks | side_mask
            bulk_masks = ~wall_masks
            high_pass = []
            for _, field in state_halo.field_items():
                wall_energy = jnp.asarray(0.0, dtype=jnp.float64)
                bulk_energy = jnp.asarray(0.0, dtype=jnp.float64)
                for axis in range(3):
                    center = [slice(halo_width, halo_width + size) for size in owned_shape]
                    lower = list(center)
                    upper = list(center)
                    lower[axis] = slice(halo_width - 1, halo_width - 1 + owned_shape[axis])
                    upper[axis] = slice(halo_width + 1, halo_width + 1 + owned_shape[axis])
                    center_values = field[tuple(center)]
                    second_difference = field[tuple(upper)] - 2.0 * center_values + field[tuple(lower)]
                    wall_energy = wall_energy + jnp.sum(
                        jnp.square(second_difference) * wall_masks
                    )
                    bulk_energy = bulk_energy + jnp.sum(
                        jnp.square(second_difference) * bulk_masks
                    )
                high_pass.append(jnp.stack((wall_energy, bulk_energy)))
            high_pass = jnp.stack(high_pass)
            for axis_name in ("x", "y", "z"):
                high_pass = jax.lax.psum(high_pass, axis_name)

            wall_ghost_fields = []
            for _, field in state_halo.field_items():
                owned = jnp.zeros(owned_shape, dtype=jnp.float64)
                lower_x = field[halo_width - 1, halo_width:halo_width + owned_shape[1], halo_width:halo_width + owned_shape[2]]
                upper_x = field[halo_width + owned_shape[0], halo_width:halo_width + owned_shape[1], halo_width:halo_width + owned_shape[2]]
                lower_y = field[halo_width:halo_width + owned_shape[0], halo_width - 1, halo_width:halo_width + owned_shape[2]]
                upper_y = field[halo_width:halo_width + owned_shape[0], halo_width + owned_shape[1], halo_width:halo_width + owned_shape[2]]
                x_lower_values = jnp.zeros_like(owned).at[0, :, :].set(lower_x)
                x_upper_values = jnp.zeros_like(owned).at[-1, :, :].set(upper_x)
                y_lower_values = jnp.zeros_like(owned).at[:, 0, :].set(lower_y)
                y_upper_values = jnp.zeros_like(owned).at[:, -1, :].set(upper_y)
                nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
                x_lower_values = jnp.where(jax.lax.axis_index("x") == 0, x_lower_values, nan)
                x_upper_values = jnp.where(jax.lax.axis_index("x") == sharded_geometry.shard_counts[0] - 1, x_upper_values, nan)
                y_lower_values = jnp.where(jax.lax.axis_index("y") == 0, y_lower_values, nan)
                y_upper_values = jnp.where(jax.lax.axis_index("y") == sharded_geometry.shard_counts[1] - 1, y_upper_values, nan)
                wall_ghost_fields.append(
                    jnp.stack((x_lower_values, x_upper_values, y_lower_values, y_upper_values))
                )
            wall_ghost_fields = jnp.stack(wall_ghost_fields)
            inspection_diagnostics = jnp.concatenate(
                (jnp.asarray((global_max, global_index), dtype=jnp.float64), high_pass.reshape(-1))
            )
            return inspection_diagnostics, wall_ghost_fields, polarization_residual

        inspection_out_specs = (replicated_spec, wall_spec, spatial_spec)
        inspection_sharded = jax.shard_map(
            inspect_state,
            mesh=mesh,
            in_specs=(
                state_spec,
                geometry_spec,
                geometry_spec,
                geometry_spec,
            ),
            out_specs=inspection_out_specs,
            check_vma=False,
        )
        if advance_execution in ("compiled", "staged-compiled"):
            inspection = jax.jit(inspection_sharded).lower(
                state,
                cell_fields,
                map_fields,
                control_volume_fields,
            ).compile()
            inspection_action = "compiled"
        else:
            inspection = inspection_sharded
            inspection_action = "eager"
        say(
            f"[simulation] {inspection_action} snapshot/grid-scale "
            "inspection path",
        )

    def inspect_host(current_state: FciDrbEBState):
        if inspection is None:
            return None
        with jax.disable_jit(advance_execution == "eager"):
            result = inspection(
                current_state,
                cell_fields,
                map_fields,
                control_volume_fields,
            )
        jax.block_until_ready(result)
        return tuple(np.asarray(value) for value in result)

    run_meta = run_metadata or {}
    base_output_payload = {
        "u": np.asarray(global_geometry.grid.x.centers, dtype=np.float64),
        "v": np.asarray(global_geometry.grid.y.centers, dtype=np.float64),
        "theta": np.asarray(global_geometry.grid.y.centers, dtype=np.float64),
        "eta": np.asarray(global_geometry.grid.z.centers, dtype=np.float64),
        "cartesian": np.asarray(cell_positions, dtype=np.float64),
        "nfp": np.asarray(int(nfp), dtype=np.int32),
        "simulated_field_periods": np.asarray(int(nfp), dtype=np.int32),
        "toroidal_extent": np.asarray(2.0 * np.pi, dtype=np.float64),
        "shard_counts": np.asarray(sharded_geometry.shard_counts, dtype=np.int32),
        "periodic_axes": np.asarray(
            run_meta.get("periodic_axes", PERIODIC_AXES), dtype=bool
        ),
        "axis_regular_axes": np.asarray(
            run_meta.get("axis_regular_axes", AXIS_REGULAR_AXES),
            dtype=bool,
        ),
        "phi_solver_space": np.asarray(solver_space),
        "parallel_operator_scheme": np.asarray(str(parallel_operator_scheme)),
        "fci_trace_substeps": np.asarray(
            int(run_meta.get("fci_trace_substeps", 4)),
            dtype=np.int64,
        ),
        "axis_treatment": np.asarray(
            str(run_meta.get("axis_treatment", "none"))
        ),
        "angular_owner_count": np.asarray(
            int(
                -1
                if run_meta.get("angular_owner_count") is None
                else run_meta["angular_owner_count"]
            ),
            dtype=np.int64,
        ),
        "angular_alias_count": np.asarray(
            int(
                -1
                if run_meta.get("angular_alias_count") is None
                else run_meta["angular_alias_count"]
            ),
            dtype=np.int64,
        ),
        "angular_owner_profile": np.asarray(
            str(run_meta.get("angular_owner_profile", "none"))
        ),
        "angular_group_sizes": np.asarray(
            run_meta.get("angular_group_sizes") or (), dtype=np.int32
        ),
        "angular_profile_safety_ratio": np.asarray(
            float(run_meta.get("angular_profile_safety_ratio") or -1.0), dtype=np.float64
        ),
    }
    output_topology = topology_descriptor(
        str(run_meta.get("topology", "square"))
    )
    base_output_payload.update(
        {
            "topology": np.asarray(output_topology.name),
            "coordinate_names_json": np.asarray(
                json.dumps(output_topology.coordinate_names)
            ),
            "logical_extents": np.asarray(
                output_topology.logical_extents, dtype=np.float64
            ),
            "metric_mesh_shape": np.asarray(
                run_meta.get("metric_mesh_shape") or (-1, -1, -1),
                dtype=np.int64,
            ),
            "metric_radial_degree": np.asarray(
                int(run_meta.get("metric_radial_degree", -1)),
                dtype=np.int64,
            ),
            "metric_poloidal_modes": np.asarray(
                int(run_meta.get("metric_poloidal_modes", -1)),
                dtype=np.int64,
            ),
            "metric_toroidal_modes": np.asarray(
                int(run_meta.get("metric_toroidal_modes", -1)),
                dtype=np.int64,
            ),
            "eta_projection_iterations": np.asarray(
                int(run_meta.get("eta_projection_iterations", -1)),
                dtype=np.int64,
            ),
        }
    )
    base_output_payload.update(_snapshot_metric_payload(global_geometry))
    snapshot_schedule = tuple(sorted(float(value) for value in snapshot_times))
    snapshot_root = Path(snapshot_dir) if snapshot_dir is not None else output_path.parent
    metadata = dict(run_meta)
    metadata.update(
        {
            "time_integrator": str(time_integrator),
            "resolution": list(sharded_geometry.global_shape),
            "shard_counts": list(sharded_geometry.shard_counts),
            "phi_solver_space": solver_space,
            "parallel_operator_scheme": str(parallel_operator_scheme),
            "fci_trace_substeps": int(
                run_meta.get("fci_trace_substeps", 4)
            ),
            "checkpoint_every": int(checkpoint_every),
            "field_names": list(initial_state.field_names()),
            "ve_term_names": [
                "poisson_bracket",
                "parallel_self_advection",
                "collision",
                "electrostatic",
                "electron_pressure",
                "thermal_force",
                "perpendicular_diffusion",
                "parallel_viscosity",
                "characteristic_leg_upwind",
            ],
            "rhs_term_field_names": list(RHS_TERM_FIELD_NAMES),
            "rhs_term_names": {
                field: list(names)
                for field, names in zip(
                    RHS_TERM_FIELD_NAMES, RHS_TERM_NAMES, strict=True
                )
            },
            "rhs_term_statistic_names": [
                "volume_weighted_mean",
                "volume_weighted_rms",
                "maximum_absolute",
                "volume_weighted_radial_moment",
            ],
            "parallel_coefficient_names": [
                "parallel_density_safe",
                "parallel_inverse_density",
                "parallel_electron_pressure",
                "parallel_total_pressure",
                "parallel_current",
                "parallel_density_Ve_flux",
                "parallel_Te_compression_multiplier",
                "parallel_Ti_compression_multiplier",
                "parallel_Ve_pressure_multiplier",
                "parallel_vorticity_current_multiplier",
            ],
        }
    )

    def save_snapshot(
        requested_time: float,
        actual_time: float,
        step: int,
        *,
        inspected: tuple[np.ndarray, ...] | None = None,
        failure_reason: str | None = None,
        periodic_checkpoint: bool = False,
    ) -> None:
        step = int(step) + int(start_step)
        if inspected is None:
            inspected = inspect_host(state)
        snapshot_state = materialized_state(state)
        payload = dict(base_output_payload)
        payload.update(
            {
                name: np.asarray(value, dtype=np.float64)
                for name, value in snapshot_state.field_items()
            }
        )
        payload.update(
            _snapshot_parallel_coefficient_payload(
                payload,
                Bmag=payload["Bmag"],
                tau=float(parameters.tau),
                mi_over_me=float(parameters.mi_over_me),
            )
        )
        payload["time"] = np.asarray(actual_time, dtype=np.float64)
        payload["requested_snapshot_time"] = np.asarray(requested_time, dtype=np.float64)
        payload["step"] = np.asarray(step, dtype=np.int64)
        snapshot_metadata = dict(metadata)
        snapshot_metadata.update(
            {
                "actual_time": actual_time,
                "requested_time": requested_time,
                "step": step,
                "failure_reason": failure_reason,
                "diagnostic_definition": (
                    "sum of squared three-point second differences; wall is "
                    f"within {wall_term_count} cells of runtime physical sides"
                ),
            }
        )
        if inspected is not None:
            (
                diagnostic_values,
                wall_ghost_fields,
                polarization_residual,
            ) = inspected
            payload["wall_ghost_states"] = wall_ghost_fields.astype(np.float64)
            payload["polarization_residual"] = _materialize_owner_array(
                np.asarray(polarization_residual, dtype=np.float64)[None, ...],
                owner_host_geometry,
            )[0]
            payload["grid_scale_diagnostics"] = diagnostic_values.astype(np.float64)
            high_pass_values = diagnostic_values[2:].reshape(7, 2)
            snapshot_metadata["grid_scale_diagnostics"] = {
                "max_abs_Ve": float(diagnostic_values[0]),
                "max_abs_Ve_global_linear_index": int(diagnostic_values[1]),
                "high_pass_wall_bulk_sum_sq": {
                    name: [float(values[0]), float(values[1])]
                    for name, values in zip(
                        initial_state.field_names(), high_pass_values, strict=True
                    )
                },
            }
            snapshot_metadata["polarization_residual"] = {
                "maximum_absolute": float(
                    np.max(np.abs(payload["polarization_residual"]))
                ),
                "root_mean_square": float(
                    np.sqrt(np.mean(np.square(payload["polarization_residual"])))
                ),
            }
            say(
                _grid_scale_line(
                    "snapshot", initial_state.field_names(), diagnostic_values
                ),
            )
        payload["run_metadata_json"] = np.asarray(json.dumps(snapshot_metadata, sort_keys=True))
        if failure_reason is not None:
            checkpoint_path = output_path.with_name(
                f"{output_path.stem}.failure_step{int(step):06d}.npz"
            )
        elif periodic_checkpoint:
            checkpoint_path = snapshot_root / (
                f"{output_path.stem}.checkpoint_step{int(step):06d}.npz"
            )
        else:
            checkpoint_path = snapshot_root / (
                f"{output_path.stem}.snapshot_t"
                f"{_format_snapshot_time(requested_time)}.npz"
            )
        _atomic_save_npz(checkpoint_path, **payload)
        if periodic_checkpoint:
            say(
                f"[checkpoint] saved t={actual_time:.6e}, step={step}: "
                f"{checkpoint_path}",
            )
        elif failure_reason is None:
            say(
                f"[snapshot] saved requested t={requested_time:.6e}, "
                f"actual t={actual_time:.6e}, step={step}: {checkpoint_path}",
            )
        else:
            report_alert(
                f"[failure-checkpoint] saved t={actual_time:.6e}, "
                f"step={step}, reason={failure_reason}: {checkpoint_path}",
            )

    initial_output_state = materialized_state(state)
    history: dict[str, list[np.ndarray]] = {
        name: [np.asarray(value, dtype=history_numpy_dtype)]
        for name, value in initial_output_state.field_items()
    }
    em_rows: list[list[float]] = []

    def record_em(time_value: float, *, frames: bool, show: bool = True) -> None:
        """Energies (magnetic, ExB, electron and ion kinetic, thermal) of the canonical state; ``apar`` frames."""

        _, apar, energies = em_view[0](state)
        em_rows.append([float(time_value), *(float(v) for v in np.asarray(energies))])
        if show and say is not quiet_status:
            say("[em] t={:.6e} magnetic={:.6e} ExB={:.6e} electron_kinetic={:.6e} ion_kinetic={:.6e} "
                "thermal={:.9e}".format(*em_rows[-1]))
        if frames:
            history.setdefault("apar", []).append(
                np.asarray(materialized_owner_array(apar), dtype=history_numpy_dtype)
            )

    if em_view:
        record_em(float(start_time), frames=True)
    saved_times = [float(start_time)]
    next_snapshot = 0
    while next_snapshot < len(snapshot_schedule) and snapshot_schedule[next_snapshot] <= start_time + 1.0e-14:
        save_snapshot(snapshot_schedule[next_snapshot], float(start_time), 0)
        next_snapshot += 1
    simulation_start = time.perf_counter()
    next_status_at = simulation_start
    accumulated_step_seconds = 0.0
    accumulated_operator_seconds = 0.0
    accumulated_gmres_seconds = 0.0
    accumulated_gmres_iterations = 0.0
    relaxed_phi_acceptances = 0

    def fail_step(message: str, reason: str, error: str) -> None:
        """Report a rejected step, write a failure checkpoint and stop."""

        report_alert(message)
        _print_rk_stage_diagnostics(field_names, rk_stage_diagnostics_host)
        save_snapshot(current_time, current_time, step, failure_reason=reason)
        raise FloatingPointError(error)

    def execute_advance(*advance_args):
        with jax.disable_jit(advance_execution == "eager"):
            return compiled_advance(*advance_args)

    wall_ledger_rows: list[list[float]] = []
    def wall_ledger_kernel(local_state, cell_fields_owned, map_fields_owned, control_volume_fields_owned):
        model = build_local_model(cell_fields_owned, map_fields_owned, control_volume_fields_owned)
        totals = model.wall_flux_ledger(local_state)
        for axis_name in ("x", "y", "z"):
            totals = jax.lax.psum(totals, axis_name)
        return totals

    wall_ledger = jax.jit(jax.shard_map(
        wall_ledger_kernel,
        mesh=mesh,
        in_specs=(state_spec, geometry_spec, geometry_spec, geometry_spec),
        out_specs=replicated_spec,
        check_vma=False,
    ))

    def wall_totals(current_state) -> np.ndarray:
        with jax.disable_jit(advance_execution == "eager"):
            return np.asarray(wall_ledger(current_state, cell_fields, map_fields, control_volume_fields))

    run_check = np.zeros(14)  # sums over the run: 10 step columns, then dN, dW_e, dW_i, dP

    def record_wall_ledger(time_value: float, step_ledger=None, split_change=None, *, show: bool = True) -> None:
        """``split_change``: inventory change of the neutral split substep (removed from dN, dW, dP)."""

        if wall_ledger is None:
            return
        totals = wall_totals(state)
        step = np.zeros(10)  # the initial row: no step has been applied
        if step_ledger is not None:
            c = np.asarray(step_ledger, dtype=np.float64)
            half = 0.5 * float(timestep)
            applied = half * (c[0:4] + c[8:12])
            face = half * (c[4:8] + c[12:16])
            step = np.concatenate((np.stack((applied, face), axis=1).ravel(), half * c[16:18].sum(keepdims=True),
                                   half * c[18:20].sum(keepdims=True)))
        wall_ledger_rows.append([float(time_value), *(float(v) for v in totals), *(float(v) for v in step)])
        if show and say is not quiet_status:
            say(
                "[wall] t={:.6e} particle={:.6e} momentum={:.6e} q_e={:.6e} q_i={:.6e} q_kin={:.6e} "
                "current={:.3e} |current|={:.3e} legs={:.0f} N={:.9e} W_e={:.9e} W_i={:.9e} K_i={:.9e}".format(
                    *wall_ledger_rows[-1][:13]
                ),
            )
        if step_ledger is None or len(wall_ledger_rows) < 2:
            return
        previous, row = wall_ledger_rows[-2], wall_ledger_rows[-1]
        change = np.array([row[k] - previous[k] for k in (9, 10, 11, 18)])
        if split_change is not None:
            change -= np.asarray([split_change[k] for k in (8, 9, 10, 17)])
        run_check[:] += np.concatenate((step, change))
        if not show or say is quiet_status:
            return
        tiny = 1.0e-300
        diff = np.array(balance_mismatch(applied, face))
        # the signed wall momentum cancels against the leg pressure to round-off: scale P by the wall term
        diff[3] = (applied[3] - face[3]) / max(abs(row[15]) * float(timestep), tiny)
        say(
            "[wall-step] (applied-face)/max: n={:.2e} W_e={:.2e} W_i={:.2e} P={:.2e} | explicit sum V dn / wall "
            "loss={:.2e}".format(*diff, step[8] / max(abs(face[0]), tiny)),
        )
        say(
            "[wall-run] t={:.6e} dN={:.6e} int face={:.6e} int explicit={:.3e} closure={:.2e} of the wall loss | "
            "dW-int face (bulk, not claimed) W_e={:.3e} W_i={:.3e}".format(
                float(time_value), *run_check[[10, 1, 8]], (run_check[10] - run_check[8] - run_check[1]) / abs(run_check[1]),
                run_check[11] - run_check[3], run_check[12] - run_check[5],
            ),
        )

    record_wall_ledger(float(start_time))

    neutral_rows: list[list[float]] = []
    if neutrals is not None:
        neutral_grid = fci_neutrals.build_neutral_grid(global_geometry, owner_host_geometry)
        x_label = np.asarray(global_geometry.grid.x.centers, dtype=np.float64)[:, None, None]
        profile = (
            np.exp(-(1.0 - x_label) / float(neutral_initial_decay_length))
            if neutral_initial_decay_length > 0.0
            else np.ones_like(x_label)
        )
        owner_mask = np.asarray(neutral_grid.owner)
        neutral_initial = (
            neutral_restart
            if neutral_restart is not None
            else (
                float(neutral_initial_density) * np.broadcast_to(profile, global_geometry.shape),
                np.zeros(global_geometry.shape),
                np.full(global_geometry.shape, neutrals.neutral_temperature),
            )
        )
        neutral_density, neutral_velocity, neutral_temperature = (
            jax.device_put(np.where(owner_mask, np.asarray(field, dtype=np.float64), fill), state_sharding)
            for field, fill in zip(neutral_initial, (0.0, 0.0, neutrals.neutral_temperature))
        )

        def neutral_split_kernel(current, nn, un, tn, wall_loss_rate=None):
            inventories = lambda c, nn_, un_, tn_: jnp.stack(fci_neutrals.inventories(
                c.density, c.Vi, c.Te, c.Ti, nn_, neutral_grid, neutrals, tn_, un_))
            before = inventories(current, nn, un, tn)
            source = (
                None
                if wall_loss_rate is None
                else fci_neutrals.recycled_neutral_source(
                    wall_loss_rate, recycling.coefficient, neutral_grid.owner
                )
            )
            energy = None if source is None else recycled_energy_per_atom * source
            n, vi, te, ti, nn_new, un_new, tn_new, ledger, ionisation = fci_neutral_fluid.neutral_fluid_step(
                current.density, current.Vi, current.Te, current.Ti, nn, un, tn, dt, neutral_grid, neutrals,
                volume_source=source, volume_energy=energy,
            )
            after = inventories(current.replace(density=n, Vi=vi, Te=te, Ti=ti), nn_new, un_new, tn_new)
            return (
                current.replace(density=n, Vi=vi, Te=te, Ti=ti),
                nn_new, un_new, tn_new,
                ledger,
                jnp.concatenate((before, after)),
                ionisation,
            )

        neutral_split = _jit(neutral_split_kernel)
        neutral_history = [[np.asarray(materialized_owner_array(f), dtype=history_numpy_dtype)] for f in (
            neutral_density, neutral_velocity, neutral_temperature)]
        ionisation_field = jnp.zeros_like(neutral_density)
        cumulative_sinks = np.zeros(2)  # electron energy loss, wall energy loss
        inventory0 = None
        recycling_rows: list[list[float]] = []
        recycled_energy_per_atom = (
            0.0 if recycling is None else recycling.energy_per_atom(neutrals.reference_temperature_ev)
        )
        nuclei_previous = float(np.asarray(jax.jit(
            lambda c, nn: fci_neutrals.inventories(c.density, c.Vi, c.Te, c.Ti, nn, neutral_grid, neutrals)[0]
        )(state, neutral_density)))
        ledger_columns = fci_neutral_fluid.FLUID_LEDGER_COLUMNS
        say(
            "[neutrals] fluid neutrals (n_n, u_n, T_n) on ("
            + (
                f"{'reflecting' if neutrals.wall_absorption == 0.0 else f'absorbing p={neutrals.wall_absorption:.3g}'} wall, no recycling); "
                if recycling is None
                else f"recycling R={recycling.coefficient:.4g} of the applied ion wall flux into the wall cells, "
                f"energy {recycling.energy} = {recycled_energy_per_atom * neutrals.reference_temperature_ev:.4g} eV/atom); "
            )
            + 
            f"Te0={neutrals.reference_temperature_ev:.3f} eV, n0={neutrals.reference_density_m3:.3e} m^-3, "
            f"initial T_n={neutrals.neutral_temperature_ev:.3f} eV, "
            f"time unit={fci_neutrals.time_unit_s(neutrals.reference_temperature_ev):.3e} s",
        )

    for step in range(1, int(num_steps) + 1):
        step_start = time.perf_counter()
        step_time = float(start_time) + (step - 1) * float(timestep)
        if phase_timer is not None:
            phase_timer.begin_step()
        (
            state,
            diagnostics,
            gmres_iterations,
            gmres_stage_diagnostics,
            rk_stage_diagnostics,
            step_ledger,
            *wall_loss_output,
        ) = execute_advance(
            state,
            cell_fields,
            map_fields,
            control_volume_fields,
            jnp.asarray(
                step_time,
                dtype=jnp.float64,
            ),
        )
        jax.block_until_ready(
            (
                state,
                diagnostics,
                gmres_iterations,
                gmres_stage_diagnostics,
                rk_stage_diagnostics,
            )
        )
        if owner_host_geometry is not None:
            _assert_owner_sparse(state, owner_host_geometry)
        step_end = time.perf_counter()
        step_seconds = step_end - step_start
        final_step = step == int(num_steps)
        show_step = say is not quiet_status and (
            terminal or step == 1 or final_step or step_end >= next_status_at
        )
        if show_step:
            next_status_at = step_end + STEP_STATUS_INTERVAL_SECONDS
        if phase_timer is None:
            operator_seconds = None
            gmres_seconds = None
        else:
            operator_seconds, gmres_seconds = phase_timer.finish_step()
            accumulated_operator_seconds += operator_seconds
            accumulated_gmres_seconds += gmres_seconds
        accumulated_step_seconds += step_seconds
        current_time = float(start_time) + step * float(timestep)
        split_change = None
        if neutrals is not None:
            totals_before_split = wall_totals(state) if wall_ledger is not None else None
            state, neutral_density, neutral_velocity, neutral_temperature, neutral_ledger, neutral_inventory, \
                ionisation_field = neutral_split(state, neutral_density, neutral_velocity, neutral_temperature,
                                                 *wall_loss_output)
            state = state.map_fields(lambda value: jax.device_put(value, state_sharding))
            neutral_density, neutral_velocity, neutral_temperature = (
                jax.device_put(f, state_sharding) for f in (neutral_density, neutral_velocity, neutral_temperature))
            if totals_before_split is not None:
                split_change = wall_totals(state) - totals_before_split
            neutral_ledger = np.asarray(neutral_ledger, dtype=np.float64)
            neutral_inventory = np.asarray(neutral_inventory, dtype=np.float64)
            cumulative_sinks += neutral_ledger[3:5]
            if inventory0 is None:
                inventory0 = neutral_inventory[:3]
            nuclei_b, plasma_b, neutral_b, nuclei_a, plasma_a, neutral_a = neutral_inventory
            recycled = float(neutral_ledger[7]) if recycling is not None else 0.0
            absorbed = float(neutral_ledger[14])  # nuclei the wall takes from the neutrals
            recycled_thermal = float(neutral_ledger[13])
            particle_error = (nuclei_a - nuclei_b - recycled + absorbed) / max(abs(nuclei_b), 1.0e-300)
            energy_error = (
                (plasma_a + neutral_a + neutral_ledger[3] + neutral_ledger[4]) - (plasma_b + neutral_b)
                - recycled_thermal
            ) / max(abs(neutral_ledger[3]) + abs(neutral_ledger[4]), 1.0e-300)
            if recycling is not None:
                check = np.asarray(step_ledger)
                half = 0.5 * float(timestep)
                wall_loss = -half * (check[4] + check[12])  # from the wall-face states of the stage states
                recycled_energy = recycled_energy_per_atom * recycled
                change = nuclei_a - nuclei_previous
                expected = half * (check[16] + check[17]) - (1.0 - recycling.coefficient) * wall_loss - absorbed
                recycling_rows.append([
                    current_time, wall_loss, recycled, recycled_energy, recycled_thermal,
                    recycled_energy - recycled_thermal, nuclei_a, change, expected,
                ])
                if show_step:
                    say(
                        "[recycling] t={:.6e} wall_ion_loss={:.6e} recycled={:.6e} E_rec={:.4e} "
                        "d(nuclei)={:.6e} expected={:.6e} rel={:.2e}".format(
                            current_time, wall_loss, recycled, recycled_energy, change, expected,
                            (change - expected) / max(abs(wall_loss), 1.0e-300),
                        ),
                    )
                nuclei_previous = nuclei_a
            neutral_rows.append([
                current_time, *neutral_ledger, *neutral_inventory,
                *(split_change[8:11] if split_change is not None else (np.nan,) * 3),
            ])
            if show_step:
                say(
                    "[neutrals] t={:.6e} iz={:.4e} rec={:.4e} cx={:.4e} E_loss_e={:.4e} E_wall={:.4e} "
                    "W_n={:.6e} nuclei={:.9e} split: dN/N={:.2e} dE/sinks={:.2e} diff_relres={:.1e} "
                    "max_dt_nu={:.2e} out_of_range(Te,ne,Tcx)=({:.0f},{:.0f},{:.0f})".format(
                        current_time, *neutral_ledger[:5], neutral_a,
                        nuclei_a, particle_error, energy_error, neutral_ledger[8], neutral_ledger[9],
                        *neutral_ledger[10:13],
                    ),
                )
        record_wall_ledger(current_time, step_ledger, split_change, show=show_step)

        if step % int(save_every) == 0 or step == int(num_steps):
            saved_times.append(current_time)
            output_state = materialized_state(state)
            for name, value in output_state.field_items():
                history[name].append(
                    np.asarray(value, dtype=history_numpy_dtype)
                )
            if em_view:
                record_em(current_time, frames=True, show=show_step)
            if neutrals is not None:
                for frames, field in zip(neutral_history, (neutral_density, neutral_velocity, neutral_temperature)):
                    frames.append(np.asarray(materialized_owner_array(field), dtype=history_numpy_dtype))

        diagnostics_host = np.asarray(diagnostics)
        gmres_stage_diagnostics_host = np.asarray(gmres_stage_diagnostics)
        rk_stage_diagnostics_host = np.asarray(rk_stage_diagnostics)
        gmres_iterations_host = float(np.asarray(gmres_iterations))
        gmres_relative_residual_host = float(
            np.max(gmres_stage_diagnostics_host[:, 1])
        )
        gmres_failed_host = bool(
            np.any(gmres_stage_diagnostics_host[:, 2] > 0.5)
        )
        accumulated_gmres_iterations += gmres_iterations_host
        relaxed_phi_acceptances += int(
            np.sum(
                (gmres_stage_diagnostics_host[:, 3] > 0.5)
                & (gmres_stage_diagnostics_host[:, 4] < 0.5)
            )
        )
        field_names = initial_state.field_names()
        density_index = field_names.index("density")
        Te_index = field_names.index("Te")
        Ti_index = field_names.index("Ti")
        density_min = float(diagnostics_host[density_index, 0])
        density_max = float(diagnostics_host[density_index, 1])
        Te_min = float(diagnostics_host[Te_index, 0])
        Te_max = float(diagnostics_host[Te_index, 1])
        Ti_min = float(diagnostics_host[Ti_index, 0])
        Ti_max = float(diagnostics_host[Ti_index, 1])
        temperature_min = min(Te_min, Ti_min)
        state_diagnostics = _format_state_diagnostics(field_names, diagnostics_host)
        stage_finite = bool(
            np.all(np.isfinite(rk_stage_diagnostics_host[:, :, :3]))
        )
        stage_density_min = float(
            np.min(rk_stage_diagnostics_host[:, density_index, 0])
        )
        stage_Te_min = float(
            np.min(rk_stage_diagnostics_host[:, Te_index, 0])
        )
        stage_Ti_min = float(
            np.min(rk_stage_diagnostics_host[:, Ti_index, 0])
        )
        if (
            not stage_finite
            or stage_density_min <= 0.0
            or stage_Te_min <= 0.0
            or stage_Ti_min <= 0.0
        ):
            fail_step(
                f"[diagnostics] step={step} invalid "
                f"{time_integrator} stage: "
                f"finite={stage_finite}, n_min={stage_density_min:.6e}, "
                f"Te_min={stage_Te_min:.6e}, Ti_min={stage_Ti_min:.6e}",
                f"invalid-{time_integrator}-stage",
                f"invalid {time_integrator} stage after step {step}",
            )
        if gmres_failed_host:
            stage_text = ", ".join(
                (
                    f"{name}:iters={int(values[0])},"
                    f"relres={values[1]:.3e},accepted={bool(values[3] > 0.5)}"
                )
                for name, values in zip(
                    ("imex1", "stage2-base", "imex2", "next"),
                    gmres_stage_diagnostics_host,
                    strict=True,
                )
            )
            fail_step(
                f"[diagnostics] step={step} rejected phi inversion: "
                f"{stage_text}; state={state_diagnostics}",
                "unaccepted-phi-inversion",
                f"unaccepted phi inversion after step {step}",
            )
        density_finite = np.isfinite(density_min) and np.isfinite(density_max)
        temperature_finite = all(
            np.isfinite(value) for value in (Te_min, Te_max, Ti_min, Ti_max)
        )
        if not density_finite or not temperature_finite:
            fail_step(
                f"[diagnostics] step={step} nonfinite: {state_diagnostics}",
                "nonfinite-eb-state",
                f"nonfinite EB state after step {step}",
            )
        if density_min <= 0.0 or temperature_min <= 0.0:
            fail_step(
                f"[diagnostics] step={step} positivity failure: "
                f"{state_diagnostics}",
                "nonpositive-eb-state",
                f"nonpositive density/temperature after step {step}: "
                f"n_min={density_min:.6e}, T_min={temperature_min:.6e}",
            )
        inspection_host = None
        snapshot_due = (
            next_snapshot < len(snapshot_schedule)
            and snapshot_schedule[next_snapshot] <= current_time + 1.0e-14
        )
        periodic_checkpoint_due = (
            checkpoint_every > 0
            and (step + int(start_step)) % int(checkpoint_every) == 0
        )
        if inspection_enabled and (
            (diagnostic_every > 0 and step % int(diagnostic_every) == 0)
            or snapshot_due
            or periodic_checkpoint_due
        ):
            inspection_host = inspect_host(state)
        if diagnostic_every > 0 and step % int(diagnostic_every) == 0:
            say(
                f"[diagnostics] step={step}: {state_diagnostics}",
            )
            if inspection_host is not None:
                say(
                    _grid_scale_line(
                        "diagnostics", field_names, inspection_host[0]
                    ),
                )
        while next_snapshot < len(snapshot_schedule) and snapshot_schedule[next_snapshot] <= current_time + 1.0e-14:
            save_snapshot(
                snapshot_schedule[next_snapshot],
                current_time,
                step,
                inspected=inspection_host,
            )
            next_snapshot += 1
        if periodic_checkpoint_due:
            save_snapshot(
                current_time,
                current_time,
                step,
                inspected=inspection_host,
                periodic_checkpoint=True,
            )
        if show_step:
            line = _progress_line(
                step=step,
                num_steps=int(num_steps),
                simulation_time=current_time,
                density_min=density_min,
                density_max=density_max,
                step_seconds=step_seconds,
                operator_seconds=operator_seconds,
                gmres_seconds=gmres_seconds,
                gmres_iterations=gmres_iterations_host,
                gmres_relative_residual=gmres_relative_residual_host,
                elapsed_seconds=time.perf_counter() - simulation_start,
                solver_label="gmres-iters(avg4)",
                conduction_iterations=float(np.sum(gmres_stage_diagnostics_host[:, 5])) / 2.0,
            )
            if terminal:
                say.update(line, final=final_step)
            else:
                say(line)

    def neutral_output() -> dict[str, np.ndarray]:
        mfp, kn_cell, kn_grad = jax.jit(
            lambda n, te, ti, nn, tn: fci_neutrals.knudsen_map(n, te, ti, nn, neutral_grid, neutrals, tn)
        )(state.density, state.Te, state.Ti, neutral_density, neutral_temperature)
        kn_grad = np.asarray(kn_grad)
        fractions = [float(np.mean(kn_grad < 0.1)), float(np.mean((kn_grad >= 0.1) & (kn_grad < 1.0))), float(np.mean(kn_grad >= 1.0))]
        say(
            "[neutrals] Knudsen (mfp / min(L_N, L_n)) fractions of cells: "
            f"diffusive<0.1={fractions[0]:.3f}, transitional={fractions[1]:.3f}, kinetic>=1={fractions[2]:.3f}, "
            f"fluid-valid<0.3={float(np.mean(kn_grad < 0.3)):.3f}; "
            f"mfp in [{float(np.min(mfp)):.3e}, {float(np.max(mfp)):.3e}] m; "
            f"mfp/cell in [{float(np.min(kn_cell)):.2e}, {float(np.max(kn_cell)):.2e}]; "
            f"cumulative electron energy loss={cumulative_sinks[0]:.6e}, wall={cumulative_sinks[1]:.6e}",
        )
        return {
            "neutral_density": np.stack(neutral_history[0], axis=0),
            "neutral_velocity": np.stack(neutral_history[1], axis=0),
            "neutral_temperature": np.stack(neutral_history[2], axis=0),
            "neutral_ionisation_rate": np.asarray(materialized_owner_array(ionisation_field), dtype=np.float64),
            "neutral_mean_free_path": np.asarray(mfp, dtype=np.float64),
            "neutral_knudsen_cell": np.asarray(kn_cell, dtype=np.float64),
            "neutral_knudsen_gradient": kn_grad,
            "neutral_ledger": np.asarray(neutral_rows, dtype=np.float64).reshape(-1, 1 + len(ledger_columns) + 9),
            "neutral_ledger_columns": np.asarray(
                ("time", *ledger_columns, "nuclei_before", "plasma_energy_before",
                 "neutral_energy_before", "nuclei_after", "plasma_energy_after", "neutral_energy_after",
                 # the split's change of the wall ledger's (N, W_e, W_i) inventories (nan without sheath)
                 "split_wall_particle_inventory", "split_wall_electron_energy_inventory",
                 "split_wall_ion_energy_inventory")
            ),
            **(
                {
                    "recycling_ledger": np.asarray(recycling_rows, dtype=np.float64).reshape(
                        -1, len(fci_neutrals.RECYCLING_LEDGER_COLUMNS)
                    ),
                    "recycling_ledger_columns": np.asarray(fci_neutrals.RECYCLING_LEDGER_COLUMNS),
                }
                if recycling is not None
                else {}
            ),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        times=np.asarray(saved_times, dtype=np.float64),
        u=np.asarray(global_geometry.grid.x.centers, dtype=np.float64),
        v=np.asarray(global_geometry.grid.y.centers, dtype=np.float64),
        theta=np.asarray(global_geometry.grid.y.centers, dtype=np.float64),
        eta=np.asarray(global_geometry.grid.z.centers, dtype=np.float64),
        jacobian=np.asarray(
            global_geometry.cell_metric.J,
            dtype=np.float64,
        ),
        **(
            {
                # These are output-only owner measures.  They let a
                # login-node analyzer compare final production histories at
                # fixed resolution without rebuilding geometry or replacing
                # the production advance with a test-specific operator.
                "owner_active": np.asarray(
                    owner_host_geometry.topology.is_active_owner,
                    dtype=bool,
                ),
                "owner_aggregate_volume": np.asarray(
                    owner_host_geometry.aggregate_chart_volume,
                    dtype=np.float64,
                ),
            }
            if owner_host_geometry is not None
            else {}
        ),
        Bmag=np.asarray(
            global_geometry.cell_bfield.Bmag,
            dtype=np.float64,
        ),
        B_contravariant=np.asarray(
            global_geometry.cell_bfield.B_contra,
            dtype=np.float64,
        ),
        cartesian=np.asarray(cell_positions, dtype=np.float64),
        nfp=np.asarray(int(nfp), dtype=np.int32),
        simulated_field_periods=np.asarray(int(nfp), dtype=np.int32),
        toroidal_extent=np.asarray(2.0 * np.pi, dtype=np.float64),
        shard_counts=np.asarray(sharded_geometry.shard_counts, dtype=np.int32),
        periodic_axes=np.asarray(
            metadata.get("periodic_axes", PERIODIC_AXES), dtype=bool
        ),
        axis_regular_axes=np.asarray(
            metadata.get("axis_regular_axes", AXIS_REGULAR_AXES),
            dtype=bool,
        ),
        topology=np.asarray(str(metadata.get("topology", "square"))),
        coordinate_names_json=np.asarray(
            json.dumps(
                metadata.get(
                    "coordinate_names", ("u", "v", "eta")
                )
            )
        ),
        logical_extents=np.asarray(
            metadata.get(
                "logical_extents", ((0.0, 1.0), (0.0, 1.0), (0.0, 2.0 * np.pi))
            ),
            dtype=np.float64,
        ),
        metric_mesh_shape=np.asarray(
            metadata.get("metric_mesh_shape") or (-1, -1, -1),
            dtype=np.int64,
        ),
        metric_radial_degree=np.asarray(
            int(metadata.get("metric_radial_degree", -1)),
            dtype=np.int64,
        ),
        metric_poloidal_modes=np.asarray(
            int(metadata.get("metric_poloidal_modes", -1)),
            dtype=np.int64,
        ),
        metric_toroidal_modes=np.asarray(
            int(metadata.get("metric_toroidal_modes", -1)),
            dtype=np.int64,
        ),
        eta_projection_iterations=np.asarray(
            int(metadata.get("eta_projection_iterations", -1)),
            dtype=np.int64,
        ),
        parallel_operator_scheme=np.asarray(
            str(metadata.get("parallel_operator_scheme", parallel_operator_scheme))
        ),
        fci_trace_substeps=np.asarray(
            int(metadata.get("fci_trace_substeps", 4)),
            dtype=np.int64,
        ),
        history_dtype=np.asarray(history_dtype),
        **(
            {
                "wall_ledger": np.asarray(wall_ledger_rows, dtype=np.float64),
                "wall_ledger_columns": np.asarray(WALL_LEDGER_COLUMNS),
            }
            if wall_ledger_rows
            else {}
        ),
        **{
            name: np.stack(values, axis=0)
            for name, values in history.items()
        },
        **(neutral_output() if neutrals is not None else {}),
        **(
            {
                "em_energy": np.asarray(em_rows, dtype=np.float64),
                "em_energy_columns": np.asarray(
                    ("time", "magnetic", "exb", "electron_kinetic", "ion_kinetic", "thermal")
                ),
            }
            if em_rows
            else {}
        ),
        run_metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    say(
        f"sharded EB advance completed in "
        f"{time.perf_counter() - simulation_start:.3f} s; "
        f"history written to {output_path}",
    )
    if phase_timer is not None:
        timed_total = accumulated_operator_seconds + accumulated_gmres_seconds
        say(
            "[simulation] average compiled-step timing: "
            f"total={accumulated_step_seconds / num_steps:.3f} s, "
            f"operators={accumulated_operator_seconds / num_steps:.3f} s "
            f"({100.0 * accumulated_operator_seconds / max(timed_total, 1.0e-30):.1f}%), "
            f"GMRES={accumulated_gmres_seconds / num_steps:.3f} s "
            f"({100.0 * accumulated_gmres_seconds / max(timed_total, 1.0e-30):.1f}%)",
        )
    say(
        f"[simulation] average {time_integrator} GMRES iterations: "
        f"{accumulated_gmres_iterations / num_steps:.2f} "
        f"({phi_solve_count} solves per timestep)",
    )
    acceptance_status = report_alert if relaxed_phi_acceptances else say
    acceptance_status(
        f"[simulation] phi solves accepted only under the relaxed acceptance "
        f"tolerance (strict tol missed): {relaxed_phi_acceptances} of "
        f"{4 * num_steps}",
    )
    return materialized_state(state)


def _parallel_characteristic_wall_metadata() -> dict[str, object]:
    """Describe the fixed production physical-boundary-state wall law."""

    return {
        "parallel_material_wall_flux_closure": (
            "live-characteristic-physical-boundary-state"
        ),
        "parallel_material_wall_flux_closure_source": (
            "fixed production configuration"
        ),
        "parallel_characteristic_wall_equilibrium_reference": None,
        "parallel_characteristic_wall_equilibrium_reference_source": None,
        "parallel_characteristic_wall_provenance": (
            "physical-face-trace-live-characteristic-split"
        ),
        "parallel_characteristic_wall_energy_normalizer": None,
        "parallel_characteristic_wall_energy_normalizer_source": None,
    }


def conduction_prefactors(config) -> tuple[float, float]:
    """``(kappa0_e, kappa0_i)`` of the implicit Spitzer-Harm conduction; ``(0, 0)`` when off."""

    if config.parallel_conduction == "off" or (
        config.parallel_conduction == "auto" and config.wall_closure != "bohm"
    ):
        return 0.0, 0.0
    kappa0_e, kappa0_i, _ = spitzer_prefactors(
        config.rho_star, config.mi_over_me, config.tau, config.reference_density_m3,
        config.coulomb_logarithm,
    )
    return kappa0_e, kappa0_i


def sheath_closure(config) -> SheathClosure | None:
    """The wall closure selected by a config (None = zero-flow wall)."""

    if config.wall_closure == "zero-flow":
        return None
    gamma_e = float(config.electron_heat_transmission)
    return SheathClosure(
        electron_heat_transmission=gamma_e if gamma_e > 0.0 else None,
        ion_heat_transmission=float(config.ion_heat_transmission),
        secondary_electron_emission=float(config.secondary_electron_emission),
        potential=str(config.sheath_potential),
    )


def neutral_parameters(config) -> fci_neutrals.NeutralParameters | None:
    """The neutral model selected by a config (None = no neutrals)."""

    if not config.neutrals:
        return None
    checks = (
        (config.neutral_temperature_ev > 0.0, "neutral_temperature_ev must be positive"),
        (config.neutral_initial_density >= 0.0, "neutral_initial_density must be nonnegative"),
        (config.neutral_initial_decay_length >= 0.0, "neutral_initial_decay_length must be nonnegative"),
        (config.neutral_reaction_substeps >= 1, "neutral_reaction_substeps must be positive"),
        (0.0 <= config.neutral_wall_absorption <= 1.0, "neutral_wall_absorption must lie in [0, 1]"),
        (0.0 <= config.neutral_wall_energy_reflection <= 1.0, "neutral_wall_energy_reflection must lie in [0, 1]"),
    )
    for ok, message in checks:
        if not ok:
            raise ValueError(message)
    reference_temperature = fci_neutrals.reference_temperature_ev(float(config.rho_star))
    return fci_neutrals.NeutralParameters(
        reference_density_m3=float(config.reference_density_m3),
        reference_temperature_ev=reference_temperature,
        neutral_temperature_ev=float(config.neutral_temperature_ev),
        tau=float(config.tau),
        reaction_substeps=int(config.neutral_reaction_substeps),
        wall_absorption=float(config.neutral_wall_absorption),
        wall_energy_reflection=float(config.neutral_wall_energy_reflection),
    )


def recycling_parameters(config) -> fci_neutrals.RecyclingParameters | None:
    """The wall recycling selected by a config (None = off)."""

    if not getattr(config, "recycling", False):
        return None
    checks = (
        (bool(config.neutrals), "recycling requires neutrals = true"),
        (str(config.wall_closure) == "bohm", "recycling requires the Bohm wall closure"),
        (0.0 <= config.recycling_coefficient <= 1.0, "recycling_coefficient must lie in [0, 1]"),
        (config.recycling_energy in ("franck-condon", "wall"), "recycling_energy must be 'franck-condon' or 'wall'"),
        (config.recycling_franck_condon_energy_ev >= 0.0, "recycling_franck_condon_energy_ev must be nonnegative"),
        (config.recycling_wall_temperature_ev >= 0.0, "recycling_wall_temperature_ev must be nonnegative"),
    )
    for ok, message in checks:
        if not ok:
            raise ValueError(message)
    return fci_neutrals.RecyclingParameters(
        coefficient=float(config.recycling_coefficient),
        energy=str(config.recycling_energy),
        franck_condon_energy_ev=float(config.recycling_franck_condon_energy_ev),
        wall_temperature_ev=float(config.recycling_wall_temperature_ev),
    )


@dataclass(frozen=True)
class HsxPhysics:
    """The ``[physics]`` table: ``electromagnetic`` adds A_par, magnetic flutter and electron inertia."""

    electromagnetic: bool = False
    beta: float = 1.0e-3  # Ampere coefficient mu0 n0 Te0 / (rho_star^2 B0^2)

    def __post_init__(self) -> None:
        if self.electromagnetic and not self.beta > 0.0:
            raise ValueError("[physics] beta must be positive when electromagnetic")


def sharded_solver_notices(shard_counts, args) -> list[str]:
    """What a run on several shards does differently from one shard, one line each."""

    shards = int(np.prod(shard_counts))
    if shards == 1:
        return []
    notices = []
    if args.gmres_preconditioner == "auto":
        notices.append(f"[solver] {shards} shards: gmres_preconditioner 'auto' is line-u (line-uy-pardiag runs "
                       "only on one shard); results agree with one shard to the GMRES tolerance")
    if args.implicit_current_phi_pair:
        notices.append(f"[solver] {shards} shards: the implicit current-phi pair is applied matrix-free "
                       "(its sparse rows are assembled only on one shard)")
    return notices


@dataclass(frozen=True)
class HsxBlobConfig:
    """One HSX FCI blob run.

    Field names are the keys of a deck's ``[fci_braginskii]`` table.  These defaults are the only
    default table: the argument parser and the TOML loader both read them.
    """

    geometry: Path | None = None
    shard_counts: tuple[int, int, int] = (1, 1, 1)
    halo_width: int = 2
    map_interpolation: str = "bilinear"
    filament_cache_dir: Path = DEFAULT_FILAMENT_CACHE_DIR
    no_filament_cache: bool = False
    rebuild_filament_cache: bool = False
    final_time: float = 0.15
    num_steps: int = 200
    save_every: int = 1
    checkpoint_every: int = 0
    snapshot_times: tuple[float, ...] = ()
    snapshot_dir: Path | None = None
    restart_from: Path | None = None
    restart_frame: int = -1
    diagnostic_every: int = 0
    blob_initialization: str = "field-aligned"
    density_amplitude: float = 0.05
    temperature_amplitude: float = 0.0
    blob_center: tuple[float, float] = (0.65, 0.50)
    blob_width: float = 0.10
    blob_reference_eta: float = float(np.pi)
    blob_parallel_half_length: float = float(np.pi)
    fieldline_substeps_per_plane: int = 4
    toroidal_perturbation_amplitude: float = 0.0
    toroidal_perturbation_mode: int = 1
    toroidal_perturbation_phase: float = 0.0
    tau: float = 1.0
    rho_star: float = 5.0e-4
    mi_over_me: float = 1836.0
    perp_diffusion: float = 1.0e-5
    parallel_diffusion: float = 0.0
    parallel_dissipation: float = 0.1
    parallel_conduction: str = "auto"
    reference_density_m3: float = 1.0e19
    coulomb_logarithm: float = 15.0
    heat_flux_limiter: float = 0.0
    electron_collision_frequency: float = 0.0
    implicit_current_phi_pair: bool = True
    wall_closure: str = "bohm"
    electron_heat_transmission: float = 0.0
    ion_heat_transmission: float = 2.5
    secondary_electron_emission: float = 0.0
    neutrals: bool = False
    neutral_temperature_ev: float = 3.0
    neutral_initial_density: float = 0.01
    neutral_initial_decay_length: float = 0.1
    neutral_reaction_substeps: int = 1
    neutral_wall_absorption: float = 0.0
    neutral_wall_energy_reflection: float = 1.0
    sheath_potential: str = "ambipolar"
    recycling: bool = False
    recycling_coefficient: float = 0.99
    recycling_energy: str = "franck-condon"
    recycling_franck_condon_energy_ev: float = 3.0
    recycling_wall_temperature_ev: float = 0.025
    advance_execution: str = "staged-compiled"
    gmres_acceptance_tolerance: float = 5.0e-5
    gmres_target_tolerance: float = 0.0
    gmres_max_iterations: int = 500
    gmres_restart: int = 100
    gmres_residual_correction_steps: int = 1
    gmres_preconditioner: str = "auto"
    no_phase_timing: bool = False
    geometry_only: bool = False
    output: Path = SCRIPT_DIR / "hsx_blob_history.npz"

    def __post_init__(self) -> None:
        for name, allowed in (
            ("blob_initialization", ("field-aligned", "logical")),
            ("advance_execution", ("compiled", "staged-compiled", "eager")),
            ("parallel_conduction", ("auto", "spitzer", "off")),
            ("gmres_preconditioner", GMRES_PRECONDITIONERS),
            ("map_interpolation", MAP_INTERPOLATIONS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"[fci_braginskii] {name} must be one of {allowed}")
        if self.wall_closure not in WALL_CLOSURES:
            raise ValueError(f"[fci_braginskii] wall_closure must be one of {WALL_CLOSURES}")
        if not self.parallel_dissipation >= 0.0:
            raise ValueError("[fci_braginskii] parallel_dissipation must be non-negative")
        if not (self.reference_density_m3 > 0.0 and self.coulomb_logarithm > 0.0 and self.heat_flux_limiter >= 0.0):
            raise ValueError(
                "[fci_braginskii] reference_density_m3 and coulomb_logarithm must be positive, "
                "heat_flux_limiter non-negative"
            )
        sheath_closure(self)
        neutral_parameters(self)
        recycling_parameters(self)


def load_hsx_blob_deck(path: str | Path) -> HsxBlobConfig:
    """Read an ``[model] backend = "fci_braginskii"`` TOML deck.

    Relative paths resolve against the deck directory; unknown tables or keys
    are errors.  The generic schema loader lives in :mod:`drbx.deck`.
    """

    from ..deck import load_deck

    backend, config = load_deck(path)
    if backend != FCI_BRAGINSKII_BACKEND:
        raise ValueError(f'[model] backend must be "{FCI_BRAGINSKII_BACKEND}"')
    return config["fci_braginskii"]


def _deck_error(message: str) -> None:
    raise SystemExit(f"error: {message}")


def run(
    args: HsxBlobConfig,
    *,
    physics: HsxPhysics = HsxPhysics(),
    fail: Callable[[str], object] = _deck_error,
    say: Callable[[str], None] = console_status,
) -> None:
    """Load geometry and advance one run, with routine status sent to ``say``."""

    say = primary_status(say)
    geometry_start = time.perf_counter()
    try:
        simulation_geometry = load_fci_simulation_geometry(args.geometry)
        descriptor = topology_descriptor(simulation_geometry.topology_name)
        geometry_manifest_sha256 = hashlib.sha256(
            (args.geometry / "manifest.json").read_bytes()
        ).hexdigest()
    except (OSError, KeyError, TypeError, ValueError) as error:
        fail(f"could not load geometry artifact: {error}")
    if simulation_geometry.polar_angular_geometry is None:
        fail("toroidal geometry artifacts must include the RLP topology")
    geometry_metadata = simulation_geometry.metadata
    resolution = tuple(int(value) for value in simulation_geometry.geometry.shape)
    say(
        f"[geometry] artifact={args.geometry}; topology={descriptor.name}; "
        f"shape={resolution}; manifest_sha256={geometry_manifest_sha256}; "
        f"trace_substeps={geometry_metadata.get('trace_substeps')}",
    )
    say(
        "[simulation] flux_framework=production-split; "
        "parallel_velocities=cell-centered; "
        "parallel_flux_pairing=support-core; "
        "parallel_characteristic_wall_law=physical-boundary-state; "
        "parallel_boundary_pairing=characteristic-sat; "
        "parallel_short_leg_treatment=local-backward-euler; "
        "parallel_short_leg_selection=all-physical-walls",
    )
    if resolution[1] % 2:
        fail("toroidal global NTHETA must be even")
    shard_counts = tuple(int(value) for value in args.shard_counts)
    if any(value < 1 for value in shard_counts):
        fail("shard_counts entries must be positive")
    if shard_counts[0] != 1 or shard_counts[1] != 1:
        fail(
            "production sharding is eta-only; use shard_counts = [1, 1, NETA_SHARDS]"
        )
    for axis, (cell_count, shard_count) in enumerate(
        zip(resolution, shard_counts)
    ):
        if cell_count % shard_count:
            fail(
                f"resolution axis {axis} ({cell_count}) is not divisible by "
                f"shard count {shard_count}"
            )
    try:
        mesh = make_shard_mesh(shard_counts)
    except (RuntimeError, ValueError) as error:
        fail(str(error))
    if args.num_steps < 1:
        fail("num_steps must be positive")
    if args.final_time <= 0.0:
        fail("final_time must be positive")
    if args.save_every < 1:
        fail("save_every must be positive")
    if args.checkpoint_every < 0:
        fail("checkpoint_every must be nonnegative")
    if any(float(value) < 0.0 for value in args.snapshot_times):
        fail("snapshot_times must be nonnegative")
    if any(float(value) > float(args.final_time) for value in args.snapshot_times):
        fail("snapshot_times must not exceed final_time")
    if len(set(float(value) for value in args.snapshot_times)) != len(args.snapshot_times):
        fail("snapshot_times must not contain duplicates")
    if args.gmres_target_tolerance < 0.0:
        fail("gmres_target_tolerance must be nonnegative")
    if args.gmres_acceptance_tolerance < 0.0:
        fail("gmres_acceptance_tolerance must be nonnegative")
    if args.gmres_max_iterations < 1:
        fail("gmres_max_iterations must be positive")
    if args.gmres_restart < 1:
        fail("gmres_restart must be positive")
    if args.gmres_residual_correction_steps < 0:
        fail("gmres_residual_correction_steps must be nonnegative")
    if args.halo_width < 1:
        fail("halo_width must be positive")
    if args.density_amplitude < 0.0:
        fail("density_amplitude must be nonnegative")
    if args.temperature_amplitude < 0.0:
        fail("temperature_amplitude must be nonnegative")
    if args.blob_width <= 0.0:
        fail("blob_width must be positive")
    if not 0.0 < args.blob_parallel_half_length <= np.pi:
        fail(
            "blob_parallel_half_length must lie in (0, pi]"
        )
    if args.fieldline_substeps_per_plane < 1:
        fail("fieldline_substeps_per_plane must be positive")
    if args.diagnostic_every < 0:
        fail("diagnostic_every must be nonnegative")
    try:
        neutral_params = neutral_parameters(args)
        recycling_params = recycling_parameters(args)
    except ValueError as error:
        fail(str(error))
    if not 0.0 <= args.toroidal_perturbation_amplitude < 1.0:
        fail(
            "toroidal_perturbation_amplitude must lie in [0, 1)"
        )
    if args.toroidal_perturbation_mode < 1:
        fail("toroidal_perturbation_mode must be positive")
    if args.blob_initialization == "field-aligned":
        if args.temperature_amplitude != 0.0:
            fail(
                "temperature_amplitude must be zero for the density-only "
                "field-aligned filament"
            )
        if args.toroidal_perturbation_amplitude != 0.0:
            fail(
                "toroidal_perturbation_amplitude must be zero for the "
                "field-aligned filament; its finite parallel envelope "
                "already breaks field-period symmetry"
            )
    global_geometry = simulation_geometry.geometry
    cell_positions = simulation_geometry.cell_positions
    nfp = simulation_geometry.nfp
    lowering_start = time.perf_counter()
    say(
        f"[geometry] preparing shard-local geometry inputs "
        f"(shards={shard_counts}, halo_width={int(args.halo_width)})",
    )
    for notice in sharded_solver_notices(shard_counts, args):
        say(notice)
    sharded_geometry = build_local_fci_geometries(
        global_geometry,
        shard_counts,
        halo_width=int(args.halo_width),
        periodic_axes=descriptor.periodic_axes,
        axis_regular_axes=descriptor.axis_regular_axes,
        map_interpolation=str(args.map_interpolation),
    )
    control_volume_field_count = RLP_PACKED_FIELD_COUNT
    owner_host_geometry = simulation_geometry.polar_angular_geometry
    # None when the topology stage checkpoint was reused (the ratio is not stored)
    angular_profile_safety_ratio = float(
        geometry_metadata["angular_profile_safety_ratio"] or float("nan")
    )
    say(
        f"[angular-rlp-host] profile={owner_host_geometry.angular_group_size.tolist()} "
        f"minimum_width_ratio={angular_profile_safety_ratio:.6g}",
    )
    (
        control_volume_descriptor,
        control_volume_fields,
    ) = build_sharded_polar_angular_agglomeration_payload(
        owner_host_geometry,
        sharded_geometry.domain,
        compile_compact_transition_faces=False,
    )
    compact_transition_face_count = int(
        getattr(control_volume_descriptor, "compact_face_count", 0)
    )
    control_volume_boundary_bc = empty_angular_agglomeration_boundary_bc(
        max_rows=compact_transition_face_count
    )
    control_volume_assembler = assemble_local_polar_angular_agglomeration_geometry
    say(
        "[geometry] production eta-shardable angular RLP payload ready: "
        f"owners={int(np.count_nonzero(owner_host_geometry.topology.is_active_owner))}, "
        f"aliases={int(np.count_nonzero(owner_host_geometry.topology.is_merge_source))}, "
        f"runtime_channels={RLP_PACKED_FIELD_COUNT}, "
        f"compact_transition_faces={compact_transition_face_count}",
    )
    if not sharded_geometry.maps_valid or sharded_geometry.map_fields is None:
        fail(
            "FCI parallel operators require finite generated maps; "
            "map generation or sharded lowering was invalid"
        )
    domain = sharded_geometry.domain
    say(
        f"sharded geometry inputs ready in "
        f"{time.perf_counter() - geometry_start:.3f} s: "
        f"global={sharded_geometry.global_shape}, "
        f"owned_per_shard={domain.layout.owned_shape}, "
        f"halo_per_shard={domain.layout.cell_halo_shape}, "
        f"periodic_axes={domain.periodic_axes}, "
        f"axis_regular_axes={domain.axis_regular_axes}; "
        f"lowering={time.perf_counter() - lowering_start:.3f} s",
    )
    if args.geometry_only:
        return

    restart_time = 0.0
    restart_used = args.restart_from is not None
    neutral_restart = None
    if restart_used:
        try:
            initial_state, restart_time = _load_restart_state(
                args.restart_from,
                resolution=resolution,
                frame=int(args.restart_frame),
            )
        except (OSError, ValueError, KeyError) as error:
            fail(str(error))
        if restart_time < 0.0 or restart_time >= float(args.final_time):
            fail(
                "restart time must be nonnegative and strictly earlier than "
                "final_time"
            )
        if any(float(value) < restart_time - 1.0e-14 for value in args.snapshot_times):
            fail(
                "restart runs cannot schedule snapshots earlier than the "
                "restart time"
            )
        neutral_restart = None
        if neutral_params is not None:
            try:
                neutral_restart = _load_neutral_restart(args.restart_from, int(args.restart_frame))
            except (OSError, ValueError, KeyError, IndexError) as error:
                fail(str(error))
        say(
            f"[restart] loaded all seven fields from {args.restart_from}; "
            f"frame={int(args.restart_frame)}, start_time={restart_time:.6e}",
        )
    timestep = (float(args.final_time) - restart_time) / float(args.num_steps)
    gmres_target = resolve_gmres_target_tolerance(
        float(args.gmres_target_tolerance),
        float(args.gmres_acceptance_tolerance),
        timestep,
    )
    say(
        f"time integration: final_time={float(args.final_time):.6e}, "
        f"num_steps={int(args.num_steps)}, dt={timestep:.6e}",
    )
    diffusion = float(args.perp_diffusion)
    parallel_diffusion = float(args.parallel_diffusion)
    kappa0_e, kappa0_i = conduction_prefactors(args)
    if kappa0_e:
        say(
            f"[conduction] implicit Spitzer-Harm: kappa_e = {kappa0_e:.4g} Te^2.5, "
            f"kappa_i = {kappa0_i:.4g} Ti^2.5 (c_s0 L_ref n0; Te0 = "
            f"{spitzer_prefactors(args.rho_star, args.mi_over_me, args.tau, args.reference_density_m3, args.coulomb_logarithm)[2]:.4g} eV, "
            f"n0 = {args.reference_density_m3:.3g} m^-3, ln Lambda = {args.coulomb_logarithm:g}, "
            f"flux limiter = {args.heat_flux_limiter:g})",
        )
    parameters = FciDrbEBRhsParameters(
        tau=float(args.tau),
        mi_over_me=float(args.mi_over_me),
        rho_star=float(args.rho_star),
        phi_inversion_iterations=int(args.gmres_max_iterations),
        phi_inversion_regularization=0.0,
        density_D_perp=diffusion,
        density_D_parallel=parallel_diffusion,
        electron_temperature_chi_parallel=parallel_diffusion,
        electron_temperature_D_perp=diffusion,
        ion_temperature_chi_parallel=parallel_diffusion,
        ion_temperature_D_perp=diffusion,
        Ve_nu=float(args.electron_collision_frequency),
        Ve_D_perp=diffusion,
        Ve_parallel_viscosity=parallel_diffusion,
        Vi_D_perp=diffusion,
        Vi_parallel_viscosity=parallel_diffusion,
        vorticity_D_perp=diffusion,
        vorticity_D_parallel=parallel_diffusion,
        electron_conduction_kappa0=kappa0_e,
        ion_conduction_kappa0=kappa0_i,
        heat_flux_limiter=float(args.heat_flux_limiter),
        parallel_dissipation=float(args.parallel_dissipation),
    )
    if not restart_used:
        initial_state = build_initial_state(
            global_geometry,
            initialization=str(args.blob_initialization),
            density_amplitude=float(args.density_amplitude),
            temperature_amplitude=float(args.temperature_amplitude),
            blob_center=tuple(float(value) for value in args.blob_center),
            blob_width=float(args.blob_width),
            blob_reference_eta=float(args.blob_reference_eta),
            blob_parallel_half_length=float(args.blob_parallel_half_length),
            fieldline_substeps_per_plane=int(
                args.fieldline_substeps_per_plane
            ),
            filament_cache_dir=(
                None if args.no_filament_cache else args.filament_cache_dir
            ),
            rebuild_filament_cache=bool(args.rebuild_filament_cache),
            toroidal_perturbation_amplitude=float(
                args.toroidal_perturbation_amplitude
            ),
            toroidal_perturbation_mode=int(args.toroidal_perturbation_mode),
            toroidal_perturbation_phase=float(
                args.toroidal_perturbation_phase
            ),
            periodic_axes=descriptor.periodic_axes,
            axis_regular_axes=descriptor.axis_regular_axes,
            say=say,
        )
    if owner_host_geometry is not None:
        reused_materialized_owners = False
        if restart_used:
            (
                initial_state,
                reused_materialized_owners,
            ) = _restore_materialized_cell_owner_state(
                initial_state,
                owner_host_geometry,
            )
        if not reused_materialized_owners:
            initial_state = _aggregate_initial_owner_state(
                initial_state, owner_host_geometry
            )
        _assert_owner_sparse(initial_state, owner_host_geometry)
        say(
            "[simulation] initial cell state "
            + (
                "restored exactly from checkpoint materialized owners"
                if reused_materialized_owners
                else "volume-aggregated into canonical owners"
            )
            + "; "
            + "all seven fields use the canonical cell-owner basis",
        )
    if restart_used:
        say(
            "[simulation] using restart state; preserving all seven saved fields "
            "including phi",
        )
    elif args.blob_initialization == "field-aligned":
        say(
            "[simulation] initialized density-only field-aligned filament; "
            "Te=Ti=1, Vi=Ve=phi=vorticity=0; its finite full-torus "
            "parallel envelope breaks field-period symmetry",
        )
    elif args.toroidal_perturbation_amplitude > 0.0:
        symmetry = (
            "field-period symmetric"
            if int(args.toroidal_perturbation_mode) % int(nfp) == 0
            else "breaks field-period symmetry"
        )
        say(
            "[simulation] initial toroidal seed: "
            f"amplitude={float(args.toroidal_perturbation_amplitude):.3e}, "
            f"mode={int(args.toroidal_perturbation_mode)} ({symmetry})",
        )
    say(
        "[simulation] flux framework: production-split"
        "; curvature split=production-path; parallel material=production-path"
        "; characteristic solver=canonical-face-state",
    )
    say(
        "[simulation] curvature: production characteristic owner-face; "
        "wall closure: BC-characteristic operator trace",
    )
    say(
        "[simulation] parallel operator scheme: fci",
    )
    say(
        "[simulation] Poisson bracket scheme: "
        "material-scalar-third-order-upwind (fixed production configuration)",
    )
    say(
        "[simulation] Neumann ghost scheme: physical (fixed production configuration)",
    )
    say(
        "[simulation] parallel velocity wall BC: dirichlet-zero "
        "(fixed production configuration)",
    )
    say(
        "[simulation] parallel characteristic wall law: "
        "physical-boundary-state (fixed production configuration)",
    )
    say(
        "[simulation] parallel short-leg selection: "
        "all-physical-walls (fixed production configuration; selected "
        "material and electron Ti-force are one IMEX stage residual)",
    )
    say(
        "[simulation] GMRES settings: "
        f"target={gmres_target:.3e}, "
        f"acceptance={float(args.gmres_acceptance_tolerance):.3e}, "
        f"max_iterations={int(args.gmres_max_iterations)}, "
        f"restart={min(int(args.gmres_restart), int(args.gmres_max_iterations))}, "
        f"residual_corrections={int(args.gmres_residual_correction_steps)}, "
        f"preconditioner={args.gmres_preconditioner}, "
        + (
            "solver_space=owner-grid-RLP"
            if control_volume_descriptor is not None
            else "solver_space=full-grid"
        ),
    )
    say(
        "[simulation] time integrator: imex-ssp222",
    )
    run_full_eb(
        initial_state,
        say=say,
        global_geometry=global_geometry,
        cell_positions=cell_positions,
        nfp=nfp,
        sharded_geometry=sharded_geometry,
        mesh=mesh,
        parameters=parameters,
        gmres_target_tolerance=gmres_target,
        gmres_acceptance_tolerance=float(args.gmres_acceptance_tolerance),
        gmres_max_iterations=int(args.gmres_max_iterations),
        gmres_restart=int(args.gmres_restart),
        gmres_residual_correction_steps=int(
            args.gmres_residual_correction_steps
        ),
        gmres_preconditioner=str(args.gmres_preconditioner),
        parallel_operator_scheme="fci",
        time_integrator="imex-ssp222",
        advance_execution=str(args.advance_execution),
        num_steps=int(args.num_steps),
        timestep=timestep,
        start_time=restart_time,
        output_path=args.output,
        save_every=int(args.save_every),
        phase_timing=not bool(args.no_phase_timing),
        diagnostic_every=int(args.diagnostic_every),
        checkpoint_every=int(args.checkpoint_every),
        snapshot_times=tuple(float(value) for value in args.snapshot_times),
        snapshot_dir=args.snapshot_dir,
        implicit_current_phi_pair=bool(args.implicit_current_phi_pair),
        electromagnetic=FciEm(float(physics.beta)) if physics.electromagnetic else None,
        sheath=sheath_closure(args),
        neutrals=neutral_params,
        neutral_initial_density=float(args.neutral_initial_density),
        neutral_initial_decay_length=float(args.neutral_initial_decay_length),
        neutral_restart=neutral_restart,
        recycling=recycling_params,
        run_metadata={
            "command": " ".join(sys.argv),
            "drbx_source_root": str(DRBX_SRC),
            "geometry": str(args.geometry.resolve()),
            "geometry_manifest_sha256": geometry_manifest_sha256,
            "plasma_operator_baseline": PLASMA_OPERATOR_BASELINE,
            **_topology_metadata(descriptor),
            "restart_from": None if args.restart_from is None else str(args.restart_from),
            "restart_frame": int(args.restart_frame),
            "final_time": float(args.final_time),
            "num_steps": int(args.num_steps),
            "dt": float(timestep),
            "sharding_policy": "eta-only",
            "shard_counts": [int(value) for value in shard_counts],
            "halo_width": int(args.halo_width),
            "map_interpolation": str(args.map_interpolation),
            **{key: geometry_metadata.get(key) for key in GEOMETRY_PRODUCER_METADATA_KEYS},
            "fci_trace_substeps": geometry_metadata.get("trace_substeps"),
            "parallel_operator_scheme": "fci",
            "parallel_flux_pairing": "support-core",
            "parallel_flux_pairing_source": "fixed production configuration",
            "parallel_characteristic_wall_law": "physical-boundary-state",
            "parallel_characteristic_wall_law_source": "fixed production configuration",
            "parallel_boundary_pairing": "characteristic-sat",
            "parallel_boundary_pairing_source": "fixed production configuration",
            "parallel_short_leg_treatment": "local-backward-euler",
            "parallel_short_leg_treatment_source": "fixed production configuration",
            "parallel_short_leg_selection": "all-physical-walls",
            "parallel_short_leg_selection_source": "fixed production configuration",
            "parallel_short_leg_implicit_terms": [
                "selected-characteristic-material-action",
                "selected-mu-tau-grad-parallel-Ti",
            ],
            "parallel_short_leg_explicit_energy_pair": (
                "mu-grad-parallel-phi<->weighted-adjoint-current-divergence"
            ),
            "parallel_short_leg_time_handoff": "imex-ssp222-stage-wise",
            "curvature_wall_flux_closure": (
                "bc-characteristic-operator-trace-canonical-face-state"
            ),
            "curvature_wall_flux_closure_source": "fixed production method",
            "curvature_wall_characteristic_jump": "direct-boundary-minus-interior",
            **_parallel_characteristic_wall_metadata(),
            "field_locations": {"Vi": "cell-center", "Ve": "cell-center"},
            "perpendicular_velocity_geometry": "face-to-center-perpendicular-center-to-face",
            "tau": float(args.tau),
            "rho_star": float(args.rho_star),
            "mi_over_me": float(args.mi_over_me),
            "perp_diffusion": float(args.perp_diffusion),
            "parallel_diffusion": float(args.parallel_diffusion),
            "parallel_dissipation": float(args.parallel_dissipation),
            "parallel_conduction": (
                f"spitzer-harm, implicit, kappa0_e={kappa0_e:.8g}, kappa0_i={kappa0_i:.8g}, "
                f"limiter={float(args.heat_flux_limiter):g}" if kappa0_e else "off"
            ),
            "electron_collision_frequency": float(
                args.electron_collision_frequency
            ),
            "implicit_current_phi_pair": bool(args.implicit_current_phi_pair),
            "electromagnetic": bool(physics.electromagnetic),
            "beta": float(physics.beta),
            "wall_closure": str(args.wall_closure),
            "sheath_heat_transmission_convention": (
                "total gamma at M=1; gamma - 5/2 applied as sink, advected enthalpy carried by the wall leg"
            ),
            "electron_heat_transmission": float(args.electron_heat_transmission),
            "ion_heat_transmission": float(args.ion_heat_transmission),
            "secondary_electron_emission": float(args.secondary_electron_emission),
            **(
                {
                    "neutrals": True,
                    "neutral_model": "fluid n_n, u_n, T_n (AFN pressure diffusion, flux limiter), AMJUEL-2020, split after IMEX",
                    "reference_density_m3": float(args.reference_density_m3),
                    "neutral_reference_temperature_ev": neutral_params.reference_temperature_ev,
                    "neutral_temperature_ev": float(args.neutral_temperature_ev),
                    "neutral_initial_density": float(args.neutral_initial_density),
                    "neutral_initial_decay_length": float(args.neutral_initial_decay_length),
                    "neutral_reaction_substeps": int(args.neutral_reaction_substeps),
                    "neutral_wall": (
                        f"absorption {neutral_params.wall_absorption}, energy reflection {neutral_params.wall_energy_reflection}"
                        if neutral_params.wall_absorption > 0.0
                        else "reflecting (zero flux)"
                    ),
                    **(
                        {
                            "recycling": True,
                            "recycling_coefficient": recycling_params.coefficient,
                            "recycling_energy": recycling_params.energy,
                            "recycling_energy_per_atom_ev": recycling_params.energy_per_atom(1.0),
                            "recycling_deposit": "applied ion wall loss of the IMEX step, wall owner cells",
                        }
                        if recycling_params is not None
                        else {}
                    ),
                }
                if neutral_params is not None
                else {}
            ),
            "sheath_potential": str(args.sheath_potential),
            "time_integrator": "imex-ssp222",
            "advance_execution": str(args.advance_execution),
            "advance_execution_kernel_layout": (
                (
                    "implicit-short-leg-plus-phi",
                    "explicit-rhs",
                    "standalone-phi",
                    "stage-diagnostics",
                )
                if args.advance_execution == "staged-compiled"
                else ("monolithic-advance",)
            ),
            "flux_framework": "production-split",
            "flux_framework_source": "fixed production configuration",
            "production_characteristic_solver": "canonical-face-state",
            "production_characteristic_solver_source": "fixed production method",
            "curvature_operator": "production-characteristic-owner-face",
            "curvature_operator_source": "fixed production method",
            "parallel_material_scheme": "production-path",
            "parallel_material_scheme_source": "fixed production configuration",
            "gmres_target_tolerance": gmres_target,
            "gmres_acceptance_tolerance": float(
                args.gmres_acceptance_tolerance
            ),
            "gmres_max_iterations": int(args.gmres_max_iterations),
            "gmres_restart": int(args.gmres_restart),
            "gmres_residual_correction_steps": int(
                args.gmres_residual_correction_steps
            ),
            "gmres_preconditioner": str(args.gmres_preconditioner),
            "phi_solver_space": (
                "owner-grid-RLP"
                if control_volume_descriptor is not None
                else "full-grid"
            ),
            "neumann_ghost_scheme": "physical",
            "parallel_velocity_wall_bc": "dirichlet-zero",
            "poisson_bracket_scheme": "material-scalar-third-order-upwind",
            "poisson_bracket_scheme_source": "fixed production configuration",
            "axis_treatment": "radius-dependent-angular-rlp",
            "angular_owner_profile": "geometry-artifact",
            "angular_group_sizes": [
                int(v)
                for v in np.asarray(
                    owner_host_geometry.angular_group_size
                ).tolist()
            ],
            "angular_profile_safety_ratio": angular_profile_safety_ratio,
            "angular_owner_count": int(
                np.count_nonzero(owner_host_geometry.topology.is_active_owner)
            ),
            "angular_alias_count": int(
                np.count_nonzero(owner_host_geometry.topology.is_merge_source)
            ),
        },
        reconstruct_initial_phi=not restart_used,
        start_step=(
            _restart_step_offset(args.restart_from) if restart_used else 0
        ),
        control_volume_descriptor=control_volume_descriptor,
        control_volume_fields_host=control_volume_fields,
        control_volume_boundary_bc=control_volume_boundary_bc,
        control_volume_assembler=control_volume_assembler,
        control_volume_field_count=control_volume_field_count,
        owner_host_geometry=owner_host_geometry,
    )

