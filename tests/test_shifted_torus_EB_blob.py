from __future__ import annotations

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from drbx.geometry import (
    BFieldGeometry,
    ConservativeStencilBuilder,
    FaceBFieldGeometry,
    FciGeometry3D,
    FciMaps3D,
    LocalStencilBuilder,
    RegularFaceGeometry3D,
    Spacing3D,
    build_conservative_stencil_from_field,
    build_fci_maps_from_b_contravariant,
)
from drbx.native.fci_boundaries import (
    BC_DIRICHLET,
    BC_NEUMANN,
    BoundaryFaceBC3D,
    ConservativeStencil3D,
    CoordinateFaceValueReconstructor3D,
    CoordinateNormalDerivativeConstructor3D,
    CutWallBC3D,
    CutWallGeometry3D,
    LocalStencil1D,
    LocalStencil3D,
)
from drbx.native.fci_drb_EB_rhs import FciDrbEBBoundaryConditions, FciDrbEBRhsResult, FciDrbEBState
from drbx.native.fci_drb_EB_rhs import FciDrbEBRhsParameters
from drbx.native.fci_drb_EB_rhs import _multiply_local_stencils
from drbx.native.fci_drb_EB_rhs import compute_fci_drb_eb_rhs
from drbx.native.fci_operators import (
    _take_stencil_finite_difference,
    grad_parallel_op_direct,
    perp_laplacian_conservative_op,
)

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from test_shifted_torus_4_field_blob import build_shifted_torus_4field_geometry


radial_b_fraction = 1.0e-2
DEFAULT_INITIAL_VELOCITY_ALPHA = 1.0
DEFAULT_INITIAL_VELOCITY_ELL_FRACTION = 0.2
PERIODIC_AXES = (False, True, True)
# Lower rho is axis-regular; y and z remain standard periodic directions.
AXIS_REGULAR_AXES = (True, False, False)
WALL_SIGN_SMOOTHING_ENABLED = True
WALL_SIGN_SMOOTHING_WIDTH_CELLS = 3.0
A_N = 0.1
rho0 = 0.5
y0 = np.pi
Lrho_cells = 8.0
Ly_cells = 8.0


def _bmag_from_contravariant_components(B_contra: jnp.ndarray, g_cov: jnp.ndarray) -> jnp.ndarray:
    bmag_sq = jnp.einsum("...i,...ij,...j->...", B_contra, g_cov, B_contra)
    return jnp.sqrt(jnp.maximum(bmag_sq, 0.0))


def _normalize_periodic_axes(
    periodic_axes: tuple[bool | None, bool | None, bool | None] | None,
) -> tuple[bool, bool, bool]:
    if periodic_axes is None:
        return PERIODIC_AXES
    if len(periodic_axes) != 3:
        raise ValueError(f"periodic_axes must have length 3, got {periodic_axes}")
    return tuple(False if axis is None else bool(axis) for axis in periodic_axes)


def _axis_regular_x_stencil(stencil, field: jnp.ndarray, geometry: FciGeometry3D):
    values = jnp.asarray(field, dtype=jnp.float64)
    if values.shape != geometry.shape:
        raise ValueError(f"field must have shape {geometry.shape}, got {values.shape}")
    if geometry.shape[1] % 2:
        raise ValueError("axis-regular lower-rho mapping requires an even poloidal grid")

    half_turn = geometry.shape[1] // 2
    first_axis_ghost = jnp.roll(values[0], shift=-half_turn, axis=0)
    minus = jnp.asarray(stencil.minus, dtype=jnp.float64).at[0].set(first_axis_ghost)
    return stencil.replace(minus=minus)


def _outer_x_one_sided_local_stencil(
    stencil: LocalStencil1D,
    field: jnp.ndarray,
    geometry: FciGeometry3D,
) -> LocalStencil1D:
    values = jnp.asarray(field, dtype=jnp.float64)
    if values.shape != geometry.shape:
        raise ValueError(f"field must have shape {geometry.shape}, got {values.shape}")
    if geometry.shape[0] < 3:
        raise ValueError("outer-x second-order one-sided derivative requires at least three x cells")

    x_centers = jnp.asarray(geometry.grid.x.centers, dtype=jnp.float64)
    x0 = x_centers[-1]
    x1 = x_centers[-2]
    x2 = x_centers[-3]
    w0 = (2.0 * x0 - x1 - x2) / ((x0 - x1) * (x0 - x2))
    w1 = (x0 - x2) / ((x1 - x0) * (x1 - x2))
    w2 = (x0 - x1) / ((x2 - x0) * (x2 - x1))

    minus = jnp.asarray(stencil.minus, dtype=jnp.float64).at[-1].set(values[-2])
    plus = jnp.asarray(stencil.plus, dtype=jnp.float64).at[-1].set(values[-3])
    derivative_center_weight = jnp.asarray(stencil.derivative_center_weight, dtype=jnp.float64).at[-1].set(
        jnp.full_like(values[-1], w0)
    )
    derivative_minus_weight = jnp.asarray(stencil.derivative_minus_weight, dtype=jnp.float64).at[-1].set(
        jnp.full_like(values[-1], w1)
    )
    derivative_plus_weight = jnp.asarray(stencil.derivative_plus_weight, dtype=jnp.float64).at[-1].set(
        jnp.full_like(values[-1], w2)
    )

    return stencil.replace(
        minus=minus,
        plus=plus,
        derivative_minus_weight=derivative_minus_weight,
        derivative_center_weight=derivative_center_weight,
        derivative_plus_weight=derivative_plus_weight,
    )


def _periodic_angle_distance(angle: jnp.ndarray, center: float) -> jnp.ndarray:
    return jnp.arctan2(jnp.sin(angle - float(center)), jnp.cos(angle - float(center)))


def _periodic_angle_distance_array(angle: jnp.ndarray, center: jnp.ndarray) -> jnp.ndarray:
    return jnp.arctan2(jnp.sin(angle - center), jnp.cos(angle - center))


def _wall_sign_flip_mask(hard_sign: jnp.ndarray) -> jnp.ndarray:
    """Mark poloidal wall cells adjacent to a periodic sign flip."""

    sign_values = jnp.asarray(hard_sign, dtype=jnp.float64)
    if sign_values.ndim != 2:
        raise ValueError(f"hard_sign must have shape (ny, nz), got {sign_values.shape}")
    sign_values = jnp.where(sign_values == 0.0, 1.0, jnp.sign(sign_values))
    forward_flip = sign_values * jnp.roll(sign_values, shift=-1, axis=0) < 0.0
    return forward_flip | jnp.roll(forward_flip, shift=1, axis=0)


def _wall_sign_edge_flip_mask(hard_sign: jnp.ndarray) -> jnp.ndarray:
    sign_values = jnp.asarray(hard_sign, dtype=jnp.float64)
    if sign_values.ndim != 2:
        raise ValueError(f"hard_sign must have shape (ny, nz), got {sign_values.shape}")
    sign_values = jnp.where(sign_values == 0.0, 1.0, jnp.sign(sign_values))
    return sign_values * jnp.roll(sign_values, shift=-1, axis=0) < 0.0


def _smoothed_outer_wall_sign(
    hard_sign: jnp.ndarray,
    theta_centers: jnp.ndarray,
    width_cells: float,
) -> jnp.ndarray:
    """Smooth the outer-wall incidence sign through poloidal sign changes."""

    sign_values = jnp.asarray(hard_sign, dtype=jnp.float64)
    theta = jnp.asarray(theta_centers, dtype=jnp.float64)
    if sign_values.ndim != 2:
        raise ValueError(f"hard_sign must have shape (ny, nz), got {sign_values.shape}")
    if theta.ndim != 1 or theta.shape[0] != sign_values.shape[0]:
        raise ValueError(f"theta_centers must have shape ({sign_values.shape[0]},), got {theta.shape}")

    zero_mask = sign_values == 0.0
    sign_values = jnp.where(zero_mask, 1.0, jnp.sign(sign_values))
    edge_flip = _wall_sign_edge_flip_mask(sign_values)
    ny = int(sign_values.shape[0])
    delta = jnp.asarray(max(float(width_cells), 1.0e-12) * (2.0 * jnp.pi / float(ny)), dtype=jnp.float64)
    smooth_magnitude = jnp.ones_like(sign_values, dtype=jnp.float64)
    theta_column = theta[:, None]
    for j in range(ny):
        theta_left = theta[j]
        theta_right = theta[(j + 1) % ny]
        edge_delta = _periodic_angle_distance_array(theta_right, theta_left)
        crossing_theta = theta_left + 0.5 * edge_delta
        distance = _periodic_angle_distance_array(theta_column, crossing_theta)
        factor = jnp.abs(jnp.tanh(distance / delta))
        smooth_magnitude = jnp.where(edge_flip[j][None, :], smooth_magnitude * factor, smooth_magnitude)
    return jnp.where(zero_mask, 0.0, sign_values * smooth_magnitude)


def _outer_wall_derivative_keep_mask(
    hard_sign: jnp.ndarray,
    width_cells: float = WALL_SIGN_SMOOTHING_WIDTH_CELLS,
) -> jnp.ndarray:
    """Return False where artificial wall-sign smoothing derivatives are suppressed."""

    sign_values = jnp.asarray(hard_sign, dtype=jnp.float64)
    zero_mask = sign_values == 0.0
    smoothing_mask = _wall_sign_flip_mask(sign_values)
    radius = max(0, int(np.ceil(float(width_cells))))
    for offset in range(1, radius + 1):
        smoothing_mask = (
            smoothing_mask
            | jnp.roll(smoothing_mask, shift=offset, axis=0)
            | jnp.roll(smoothing_mask, shift=-offset, axis=0)
        )
    return ~(smoothing_mask | zero_mask)


def _x_wall_hard_sign(geometry: FciGeometry3D) -> jnp.ndarray:
    outward_sign_x = (
        jnp.zeros_like(geometry.face_bfield.x.B_contra[..., 0], dtype=jnp.float64).at[0].set(-1.0).at[-1].set(1.0)
    )
    x_bfield_normal = jnp.asarray(geometry.face_bfield.x.B_contra[..., 0], dtype=jnp.float64)
    x_wall_sign_raw = jnp.sign(outward_sign_x * x_bfield_normal)
    return jnp.where(jnp.isfinite(x_wall_sign_raw), x_wall_sign_raw, 0.0)


def _outer_x_wall_sheath_sign_data(
    geometry: FciGeometry3D,
    periodic_axes: tuple[bool | None, bool | None, bool | None] | None = PERIODIC_AXES,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return shared x-wall signs for sheath values and derivative relations."""

    normalized_periodic_axes = _normalize_periodic_axes(periodic_axes)
    x_hard_sign = _x_wall_hard_sign(geometry)
    outer_hard_sign = x_hard_sign[-1]
    outer_zero_sign_mask = outer_hard_sign == 0.0
    outer_sheath_sign = outer_hard_sign
    outer_derivative_keep_mask = jnp.ones_like(outer_hard_sign, dtype=bool)
    if WALL_SIGN_SMOOTHING_ENABLED and not normalized_periodic_axes[0]:
        outer_sheath_sign = _smoothed_outer_wall_sign(
            outer_hard_sign,
            geometry.grid.y.centers,
            WALL_SIGN_SMOOTHING_WIDTH_CELLS,
        )
        outer_sheath_sign = jnp.where(outer_zero_sign_mask, 0.0, outer_sheath_sign)
        outer_derivative_keep_mask = _outer_wall_derivative_keep_mask(
            outer_hard_sign,
            WALL_SIGN_SMOOTHING_WIDTH_CELLS,
        )
        outer_derivative_keep_mask = jnp.logical_and(outer_derivative_keep_mask, ~outer_zero_sign_mask)
    x_sheath_sign = x_hard_sign.at[-1].set(outer_sheath_sign)
    return x_hard_sign, x_sheath_sign, outer_zero_sign_mask, outer_derivative_keep_mask


def _build_eb_blob_initial_velocity_fields(
    geometry: FciGeometry3D,
    *,
    alpha_v: float = DEFAULT_INITIAL_VELOCITY_ALPHA,
    ell_fraction: float = DEFAULT_INITIAL_VELOCITY_ELL_FRACTION,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    rho = jnp.broadcast_to(jnp.asarray(geometry.grid.x.centers, dtype=jnp.float64)[:, None, None], geometry.shape)
    x_faces = getattr(geometry.grid.x, "faces", None)
    if x_faces is not None:
        x_faces_np = np.asarray(x_faces, dtype=np.float64)
        x_min = float(x_faces_np[0])
        x_max = float(x_faces_np[-1])
    else:
        x_centers = np.asarray(geometry.grid.x.centers, dtype=np.float64)
        x_widths = np.asarray(geometry.grid.x.widths, dtype=np.float64)
        x_min = float(x_centers[0] - 0.5 * x_widths[0])
        x_max = float(x_centers[-1] + 0.5 * x_widths[-1])
    lx = max(float(x_max - x_min), 1.0e-30)
    ell_v = max(float(ell_fraction) * lx, 1.0e-30)
    upper_distance = float(x_max) - rho
    wall_distance = upper_distance
    wall_weight = jnp.exp(-((wall_distance / ell_v) ** 2))

    tau = jnp.asarray(1.0, dtype=jnp.float64)
    _, x_sheath_sign, _, _ = _outer_x_wall_sheath_sign_data(geometry, PERIODIC_AXES)
    te_face_x = jnp.ones_like(x_sheath_sign, dtype=jnp.float64)
    ft_face_x = jnp.sqrt(jnp.asarray(1.0 + tau, dtype=jnp.float64))
    vi_wall_x = x_sheath_sign * jnp.sqrt(te_face_x) * ft_face_x
    ve_wall_x = x_sheath_sign * jnp.sqrt(te_face_x)

    outer_wall_vi = vi_wall_x[-1]
    outer_wall_ve = ve_wall_x[-1]
    vi = jnp.asarray(float(alpha_v), dtype=jnp.float64) * wall_weight * outer_wall_vi[None, :, :]
    ve = jnp.asarray(float(alpha_v), dtype=jnp.float64) * wall_weight * outer_wall_ve[None, :, :]
    return vi, ve


def _build_eb_blob_initial_state(
    geometry: FciGeometry3D,
    *,
    velocity_initialization: str = "zero",
) -> FciDrbEBState:
    rho = jnp.broadcast_to(jnp.asarray(geometry.grid.x.centers, dtype=jnp.float64)[:, None, None], geometry.shape)
    y = jnp.broadcast_to(jnp.asarray(geometry.grid.y.centers, dtype=jnp.float64)[None, :, None], geometry.shape)

    drho = jnp.asarray(geometry.grid.x.widths[0], dtype=jnp.float64)
    dy = jnp.asarray(geometry.grid.y.widths[0], dtype=jnp.float64)
    l_rho = float(Lrho_cells) * drho
    l_y = float(Ly_cells) * dy
    blob = jnp.exp(-((rho - float(rho0)) ** 2) / (l_rho**2)) * jnp.exp(
        -(_periodic_angle_distance(y, y0) ** 2) / (l_y**2)
    )

    density = jnp.asarray(1.0 + float(A_N) * blob, dtype=jnp.float64)
    zeros = jnp.zeros_like(density, dtype=jnp.float64)
    ones = jnp.ones_like(density, dtype=jnp.float64)
    if velocity_initialization == "zero":
        vi = zeros
        ve = zeros
    elif velocity_initialization == "sheath_taper":
        vi, ve = _build_eb_blob_initial_velocity_fields(geometry)
    else:
        raise ValueError(f"unknown velocity_initialization={velocity_initialization!r}")
    return FciDrbEBState(
        density=density,
        phi=zeros,
        Te=ones,
        Ti=ones,
        Vi=vi,
        Ve=ve,
        vorticity=zeros,
    )


def test_eb_blob_sheath_taper_initial_velocity_state_is_damped_toward_the_core() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    zero_state = _build_eb_blob_initial_state(geometry)
    taper_state = _build_eb_blob_initial_state(geometry, velocity_initialization="sheath_taper")

    np.testing.assert_allclose(np.asarray(zero_state.Ve), 0.0)
    np.testing.assert_allclose(np.asarray(zero_state.Vi), 0.0)
    assert np.max(np.abs(np.asarray(taper_state.Ve))) > 0.0
    assert np.max(np.abs(np.asarray(taper_state.Vi))) > 0.0

    middle_index = int(geometry.shape[0] // 2)
    edge_ve = np.max(np.abs(np.asarray(taper_state.Ve)[-1]))
    core_ve = np.max(np.abs(np.asarray(taper_state.Ve)[middle_index]))
    edge_vi = np.max(np.abs(np.asarray(taper_state.Vi)[-1]))
    core_vi = np.max(np.abs(np.asarray(taper_state.Vi)[middle_index]))
    assert edge_ve > core_ve
    assert edge_vi > core_vi


def test_eb_blob_sheath_taper_uses_smoothed_bc_consistent_wall_velocity() -> None:
    geometry = _build_eb_blob_geometry((8, 32, 8), construct_fci_maps=False)
    taper_state = _build_eb_blob_initial_state(geometry, velocity_initialization="sheath_taper")
    _, x_sheath_sign, _, _ = _outer_x_wall_sheath_sign_data(geometry)

    x_faces = np.asarray(geometry.grid.x.faces, dtype=np.float64)
    x_max = float(x_faces[-1])
    lx = max(float(x_faces[-1] - x_faces[0]), 1.0e-30)
    ell_v = max(float(DEFAULT_INITIAL_VELOCITY_ELL_FRACTION) * lx, 1.0e-30)
    rho = np.asarray(geometry.grid.x.centers, dtype=np.float64)
    wall_weight = np.exp(-(((x_max - rho) / ell_v) ** 2))

    expected_ve_outer = DEFAULT_INITIAL_VELOCITY_ALPHA * wall_weight[-1] * np.asarray(x_sheath_sign[-1])
    expected_vi_outer = np.sqrt(2.0) * expected_ve_outer

    np.testing.assert_allclose(np.asarray(taper_state.Ve[-1]), expected_ve_outer, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(taper_state.Vi[-1]), expected_vi_outer, rtol=1.0e-6, atol=1.0e-6)
    assert np.max(np.abs(np.asarray(taper_state.Ve[-1]))) <= DEFAULT_INITIAL_VELOCITY_ALPHA + 1.0e-6


def _axis_regular_conservative_stencil_from_field(
    field: jnp.ndarray,
    geometry: FciGeometry3D,
    periodic_axes: tuple[bool | None, bool | None, bool | None] | None,
    face_bc: BoundaryFaceBC3D | None,
) -> ConservativeStencil3D:
    normalized_periodic_axes = _normalize_periodic_axes(periodic_axes)
    base = build_conservative_stencil_from_field(
        field,
        geometry,
        normalized_periodic_axes,
        face_bc,
    )
    if normalized_periodic_axes[0] or not AXIS_REGULAR_AXES[0]:
        return base
    return base.replace(
        x=_axis_regular_x_stencil(base.x, field, geometry),
    )


def _axis_regular_local_stencil_from_field(
    field: jnp.ndarray,
    geometry: FciGeometry3D,
    periodic_axes: tuple[bool | None, bool | None, bool | None] | None,
    face_bc: BoundaryFaceBC3D | None,
    cut_wall_geometry: CutWallGeometry3D | None = None,
    cut_wall_bc: CutWallBC3D | None = None,
) -> LocalStencil3D:
    del cut_wall_geometry, cut_wall_bc
    normalized_periodic_axes = _normalize_periodic_axes(periodic_axes)
    conservative = _axis_regular_conservative_stencil_from_field(
        field,
        geometry,
        normalized_periodic_axes,
        face_bc,
    )
    x_stencil = conservative.x
    if not normalized_periodic_axes[0]:
        x_stencil = _outer_x_one_sided_local_stencil(x_stencil, field, geometry)
    return LocalStencil3D(
        x=x_stencil,
        y=conservative.y,
        z=conservative.z,
    )


conservative_stencil_builder = ConservativeStencilBuilder(
    _axis_regular_conservative_stencil_from_field
)
local_stencil_builder = LocalStencilBuilder(
    _axis_regular_local_stencil_from_field
)


def test_eb_local_stencil_uses_second_order_one_sided_outer_x_derivative() -> None:
    geometry = _build_eb_blob_geometry((4, 8, 4), construct_fci_maps=False)
    x = jnp.asarray(geometry.grid.x.centers, dtype=jnp.float64)[:, None, None]
    field = jnp.broadcast_to(x * x, geometry.shape)
    face_bc = BoundaryFaceBC3D.empty(RegularFaceGeometry3D.unit(geometry))

    stencil = local_stencil_builder(field, geometry, PERIODIC_AXES, face_bc)
    dfdx = _take_stencil_finite_difference(stencil.x)

    expected_outer = jnp.full_like(dfdx[-1], 2.0 * x[-1, 0, 0])
    np.testing.assert_allclose(np.asarray(dfdx[-1]), np.asarray(expected_outer), atol=1.0e-12)


def test_eb_conservative_stencil_keeps_default_outer_x_boundary_payload() -> None:
    geometry = _build_eb_blob_geometry((4, 8, 4), construct_fci_maps=False)
    x = jnp.asarray(geometry.grid.x.centers, dtype=jnp.float64)[:, None, None]
    field = jnp.broadcast_to(x * x, geometry.shape)
    face_bc = BoundaryFaceBC3D.empty(RegularFaceGeometry3D.unit(geometry))

    conservative = conservative_stencil_builder(field, geometry, PERIODIC_AXES, face_bc)
    local = local_stencil_builder(field, geometry, PERIODIC_AXES, face_bc)

    expected_conservative_outer_plus = 2.0 * field[-1] - field[-2]
    np.testing.assert_allclose(
        np.asarray(conservative.x.plus[-1]),
        np.asarray(expected_conservative_outer_plus),
    )
    np.testing.assert_allclose(np.asarray(local.x.plus[-1]), np.asarray(field[-3]))


def test_multiply_local_stencils_preserves_one_sided_derivative_weights() -> None:
    geometry = _build_eb_blob_geometry((4, 8, 4), construct_fci_maps=False)
    x = jnp.asarray(geometry.grid.x.centers, dtype=jnp.float64)[:, None, None]
    left_field = jnp.broadcast_to(1.0 + x, geometry.shape)
    right_field = jnp.broadcast_to(2.0 + x * x, geometry.shape)
    face_bc = BoundaryFaceBC3D.empty(RegularFaceGeometry3D.unit(geometry))

    left = local_stencil_builder(left_field, geometry, PERIODIC_AXES, face_bc)
    right = local_stencil_builder(right_field, geometry, PERIODIC_AXES, face_bc)
    product = _multiply_local_stencils(left, right)

    np.testing.assert_allclose(
        np.asarray(product.x.derivative_minus_weight),
        np.asarray(left.x.derivative_minus_weight),
    )
    np.testing.assert_allclose(
        np.asarray(product.x.derivative_center_weight),
        np.asarray(left.x.derivative_center_weight),
    )
    np.testing.assert_allclose(
        np.asarray(product.x.derivative_plus_weight),
        np.asarray(left.x.derivative_plus_weight),
    )


def _build_eb_blob_geometry(
    shape: tuple[int, int, int],
    *,
    radial_fraction: float = radial_b_fraction,
    construct_fci_maps: bool = True,
) -> FciGeometry3D:
    rho_min = 0.5 / float(shape[0])
    rho_max = 1.0 - rho_min
    base_geometry = build_shifted_torus_4field_geometry(
        shape,
        x_min=rho_min,
        x_max=rho_max,
        construct_fci_maps=False,
    )
    grid = base_geometry.grid
    cell_theta = jnp.broadcast_to(grid.y.centers[None, :, None], shape)
    cell_radial_scale = radial_fraction * jnp.asarray(base_geometry.cell_bfield.B_contra[..., 2], dtype=jnp.float64)
    cell_Bx = cell_radial_scale * jnp.cos(cell_theta)
    cell_By = jnp.asarray(base_geometry.cell_bfield.B_contra[..., 1], dtype=jnp.float64)
    cell_Bz = jnp.asarray(base_geometry.cell_bfield.B_contra[..., 2], dtype=jnp.float64)
    cell_B_contra = jnp.stack((cell_Bx, cell_By, cell_Bz), axis=-1)
    cell_bfield = BFieldGeometry(
        B_contra=cell_B_contra,
        Bmag=_bmag_from_contravariant_components(cell_B_contra, base_geometry.cell_metric.g_cov),
    )

    face_theta_x = jnp.broadcast_to(grid.y.centers[None, :, None], base_geometry.face_metric.x.shape)
    face_radial_scale_x = radial_fraction * jnp.asarray(base_geometry.face_bfield.x.B_contra[..., 2], dtype=jnp.float64)
    face_Bx_x = face_radial_scale_x * jnp.cos(face_theta_x)
    face_By_x = jnp.asarray(base_geometry.face_bfield.x.B_contra[..., 1], dtype=jnp.float64)
    face_Bz_x = jnp.asarray(base_geometry.face_bfield.x.B_contra[..., 2], dtype=jnp.float64)
    face_B_contra_x = jnp.stack((face_Bx_x, face_By_x, face_Bz_x), axis=-1)

    face_theta_y = jnp.broadcast_to(grid.y.faces[None, :, None], base_geometry.face_metric.y.shape)
    face_radial_scale_y = radial_fraction * jnp.asarray(base_geometry.face_bfield.y.B_contra[..., 2], dtype=jnp.float64)
    face_Bx_y = face_radial_scale_y * jnp.cos(face_theta_y)
    face_By_y = jnp.asarray(base_geometry.face_bfield.y.B_contra[..., 1], dtype=jnp.float64)
    face_Bz_y = jnp.asarray(base_geometry.face_bfield.y.B_contra[..., 2], dtype=jnp.float64)
    face_B_contra_y = jnp.stack((face_Bx_y, face_By_y, face_Bz_y), axis=-1)

    face_theta_z = jnp.broadcast_to(grid.y.centers[None, :, None], base_geometry.face_metric.z.shape)
    face_radial_scale_z = radial_fraction * jnp.asarray(base_geometry.face_bfield.z.B_contra[..., 2], dtype=jnp.float64)
    face_Bx_z = face_radial_scale_z * jnp.cos(face_theta_z)
    face_By_z = jnp.asarray(base_geometry.face_bfield.z.B_contra[..., 1], dtype=jnp.float64)
    face_Bz_z = jnp.asarray(base_geometry.face_bfield.z.B_contra[..., 2], dtype=jnp.float64)
    face_B_contra_z = jnp.stack((face_Bx_z, face_By_z, face_Bz_z), axis=-1)

    face_bfield = FaceBFieldGeometry(
        x=BFieldGeometry(
            B_contra=face_B_contra_x,
            Bmag=_bmag_from_contravariant_components(face_B_contra_x, base_geometry.face_metric.x.g_cov),
        ),
        y=BFieldGeometry(
            B_contra=face_B_contra_y,
            Bmag=_bmag_from_contravariant_components(face_B_contra_y, base_geometry.face_metric.y.g_cov),
        ),
        z=BFieldGeometry(
            B_contra=face_B_contra_z,
            Bmag=_bmag_from_contravariant_components(face_B_contra_z, base_geometry.face_metric.z.g_cov),
        ),
    )

    if construct_fci_maps:
        map_fields = build_fci_maps_from_b_contravariant(
            grid,
            cell_bfield.B_contra,
            cell_bfield.Bmag,
            periodic_axes=PERIODIC_AXES,
        )
        maps = FciMaps3D(
            forward_x=map_fields["forward_x"],
            forward_y=map_fields["forward_y"],
            backward_x=map_fields["backward_x"],
            backward_y=map_fields["backward_y"],
            forward_endpoint_x=map_fields["forward_endpoint_x"],
            forward_endpoint_y=map_fields["forward_endpoint_y"],
            forward_endpoint_z=map_fields["forward_endpoint_z"],
            backward_endpoint_x=map_fields["backward_endpoint_x"],
            backward_endpoint_y=map_fields["backward_endpoint_y"],
            backward_endpoint_z=map_fields["backward_endpoint_z"],
            forward_length=map_fields["forward_length"],
            backward_length=map_fields["backward_length"],
            forward_boundary=map_fields["forward_boundary"],
            backward_boundary=map_fields["backward_boundary"],
        )
    else:
        zeros = jnp.zeros(shape, dtype=jnp.float64)
        ones = jnp.ones(shape, dtype=jnp.float64)
        maps = FciMaps3D(
            forward_x=zeros,
            forward_y=zeros,
            backward_x=zeros,
            backward_y=zeros,
            forward_endpoint_x=zeros,
            forward_endpoint_y=zeros,
            forward_endpoint_z=zeros,
            backward_endpoint_x=zeros,
            backward_endpoint_y=zeros,
            backward_endpoint_z=zeros,
            forward_length=ones,
            backward_length=ones,
            forward_boundary=zeros.astype(bool),
            backward_boundary=zeros.astype(bool),
        )

    spacing = Spacing3D(
        dx=jnp.broadcast_to(grid.x.widths[:, None, None], shape),
        dy=jnp.broadcast_to(grid.y.widths[None, :, None], shape),
        dz=jnp.broadcast_to(grid.z.widths[None, None, :], shape),
    )
    return FciGeometry3D(
        grid=grid,
        maps=maps,
        spacing=spacing,
        cell_metric=base_geometry.cell_metric,
        face_metric=base_geometry.face_metric,
        cell_bfield=cell_bfield,
        face_bfield=face_bfield,
    )


def _build_eb_boundary_conditions(
    state: FciDrbEBState | jnp.ndarray,
    geometry: FciGeometry3D,
    periodic_axes: tuple[bool | None, bool | None, bool | None] | None,
    cut_wall_geometry: CutWallGeometry3D | None,
    cut_wall_bc: CutWallBC3D | None,
    *,
    face_reconstructor: CoordinateFaceValueReconstructor3D,
    normal_derivative_constructor: CoordinateNormalDerivativeConstructor3D,
) -> FciDrbEBBoundaryConditions:
    del cut_wall_geometry
    regular_face_geometry = RegularFaceGeometry3D.unit(geometry)
    empty_face_bc = BoundaryFaceBC3D.empty(regular_face_geometry)
    empty_cut_wall_bc = cut_wall_bc or CutWallBC3D.empty()
    normalized_periodic_axes = _normalize_periodic_axes(periodic_axes)
    axis_regular_axes = tuple(
        bool(axis_regular) and not bool(periodic)
        for axis_regular, periodic in zip(AXIS_REGULAR_AXES, normalized_periodic_axes)
    )

    density = jnp.asarray(getattr(state, "density", state), dtype=jnp.float64)
    phi = jnp.asarray(getattr(state, "phi", state), dtype=jnp.float64)
    Te = jnp.asarray(getattr(state, "Te", state), dtype=jnp.float64)
    Ti = jnp.asarray(getattr(state, "Ti", state), dtype=jnp.float64)
    Vi = jnp.asarray(getattr(state, "Vi", state), dtype=jnp.float64)
    zero_face_derivative = (
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64),
        jnp.zeros_like(regular_face_geometry.y_area, dtype=jnp.float64),
        jnp.zeros_like(regular_face_geometry.z_area, dtype=jnp.float64),
    )
    Te_faces = face_reconstructor.extrapolate_neumann(
        Te,
        geometry,
        normal_derivative=zero_face_derivative,
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )
    Ti_faces = face_reconstructor.extrapolate_neumann(
        Ti,
        geometry,
        normal_derivative=zero_face_derivative,
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )
    phi_faces = face_reconstructor.extrapolate(
        phi,
        geometry,
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )

    # Shared sheath parameters and x-wall sign logic.
    tau = jnp.asarray(1.0, dtype=jnp.float64)
    lambda_sheath = jnp.log(jnp.sqrt(jnp.asarray(1836.0, dtype=jnp.float64)) / (2.0 * jnp.pi))
    _, x_sheath_sign, outer_zero_sign_mask, outer_wall_derivative_keep_mask = _outer_x_wall_sheath_sign_data(
        geometry,
        normalized_periodic_axes,
    )

    Ft_faces = tuple(
        jnp.sqrt(jnp.maximum(1.0 + tau * ti_face / jnp.maximum(te_face, 1.0e-30), 0.0))
        for te_face, ti_face in zip(Te_faces, Ti_faces)
    )
    te_face_x = jnp.maximum(Te_faces[0], 1.0e-30)
    ft_face_x = Ft_faces[0]

    # Wall values for the coupled sheath conditions on the x faces.
    vi_wall_x = x_sheath_sign * jnp.sqrt(te_face_x) * ft_face_x
    phi_dirichlet_x = lambda_sheath * te_face_x
    phi_face_x = phi_faces[0].at[-1].set(phi_dirichlet_x[-1])
    ve_wall_x = x_sheath_sign * jnp.sqrt(te_face_x) * jnp.exp(lambda_sheath - phi_face_x / te_face_x)

    vi_face_values = face_reconstructor.extrapolate(
        Vi,
        geometry,
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )
    vi_outer_wall_value = jnp.where(outer_zero_sign_mask, vi_face_values[0][-1], vi_wall_x[-1])
    vi_face_values = (
        vi_face_values[0].at[-1].set(vi_outer_wall_value),
        vi_face_values[1],
        vi_face_values[2],
    )
    vi_dnormal_faces, vi_d2normal_faces = normal_derivative_constructor.normal_derivatives_from_wall_value(
        Vi,
        vi_face_values,
        geometry,
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )
    vi_dnormal_x_for_bc = vi_dnormal_faces[0].at[-1].set(
        jnp.where(outer_wall_derivative_keep_mask, vi_dnormal_faces[0][-1], 0.0)
    )
    vi_d2normal_x_for_bc = vi_d2normal_faces[0].at[-1].set(
        jnp.where(outer_wall_derivative_keep_mask, vi_d2normal_faces[0][-1], 0.0)
    )
    density_face_values = face_reconstructor.extrapolate(
        density,
        geometry,
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )

    # Normal derivatives needed by the sheath boundary relations.
    # These are outward normal derivatives on the x faces.
    density_neumann_x = jnp.where(
        outer_zero_sign_mask,
        0.0,
        -x_sheath_sign[-1]
        * (
            jnp.maximum(density_face_values[0], 1.0e-30)
            / (jnp.maximum(te_face_x, 1.0e-30) * jnp.maximum(ft_face_x, 1.0e-30))
        )
        * vi_dnormal_x_for_bc,
    )
    density_faces = face_reconstructor.extrapolate_neumann(
        density,
        geometry,
        normal_derivative=(
            density_neumann_x,
            jnp.zeros_like(regular_face_geometry.y_area, dtype=jnp.float64),
            jnp.zeros_like(regular_face_geometry.z_area, dtype=jnp.float64),
        ),
        periodic_axes=normalized_periodic_axes,
        axis_regular_axes=axis_regular_axes,
    )
    phi_neumann_x = jnp.where(
        outer_zero_sign_mask,
        0.0,
        -x_sheath_sign[-1]
        * (jnp.maximum(density_faces[0], 1.0e-30) / jnp.maximum(te_face_x, 1.0e-30))
        * vi_dnormal_x_for_bc,
    )
    vorticity_wall_x = jnp.where(
        outer_zero_sign_mask,
        0.0,
        -(
            (vi_dnormal_x_for_bc ** 2) / jnp.maximum(ft_face_x**2, 1.0e-30)
            + x_sheath_sign[-1] * jnp.sqrt(te_face_x) / jnp.maximum(ft_face_x, 1.0e-30) * vi_d2normal_x_for_bc
        ),
    )

    def _x_face_bc(kind_x: jnp.ndarray, value_x: jnp.ndarray) -> BoundaryFaceBC3D:
        return BoundaryFaceBC3D(
            kind_x=kind_x,
            kind_y=jnp.zeros_like(regular_face_geometry.y_area, dtype=jnp.int32),
            kind_z=jnp.zeros_like(regular_face_geometry.z_area, dtype=jnp.int32),
            value_x=value_x,
            value_y=jnp.zeros_like(regular_face_geometry.y_area, dtype=jnp.float64),
            value_z=jnp.zeros_like(regular_face_geometry.z_area, dtype=jnp.float64),
            # Lower rho is axis-regular topology; only the outer x face is a wall.
            mask_x=jnp.zeros_like(regular_face_geometry.x_open_mask, dtype=bool).at[-1].set(True),
            mask_y=jnp.zeros_like(regular_face_geometry.y_open_mask, dtype=bool),
            mask_z=jnp.zeros_like(regular_face_geometry.z_open_mask, dtype=bool),
        )

    density_face_bc = _x_face_bc(
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(BC_NEUMANN),
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64).at[-1].set(density_neumann_x[-1]),
    )
    if normalized_periodic_axes[0]:
        density_face_bc = empty_face_bc

    temperature_face_bc = _x_face_bc(
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(BC_NEUMANN),
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64),
    )
    if normalized_periodic_axes[0]:
        temperature_face_bc = empty_face_bc
    # vorticity_face_bc = _x_face_bc(
    #     jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(BC_NEUMANN),
    #     jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64),
    # )
    vorticity_face_bc = _x_face_bc(
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(
            jnp.where(outer_zero_sign_mask, BC_NEUMANN, BC_DIRICHLET)
        ),
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64).at[-1].set(
            jnp.where(outer_zero_sign_mask, 0.0, vorticity_wall_x[-1])
        ),
    )
    if normalized_periodic_axes[0]:
        vorticity_face_bc = empty_face_bc
    vi_face_bc = _x_face_bc(
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(
            jnp.where(outer_zero_sign_mask, BC_NEUMANN, BC_DIRICHLET)
        ),
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64).at[-1].set(
            jnp.where(outer_zero_sign_mask, 0.0, vi_wall_x[-1])
        ),
    )
    if normalized_periodic_axes[0]:
        vi_face_bc = empty_face_bc
    ve_face_bc = _x_face_bc(
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(
            jnp.where(outer_zero_sign_mask, BC_NEUMANN, BC_DIRICHLET)
        ),
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64).at[-1].set(
            jnp.where(outer_zero_sign_mask, 0.0, ve_wall_x[-1])
        ),
    )
    if normalized_periodic_axes[0]:
        ve_face_bc = empty_face_bc
    # potential_face_bc = _x_face_bc(
    #     jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(BC_NEUMANN),
    #     jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64).at[-1].set(phi_neumann_x[-1]),
    # )
    potential_face_bc = _x_face_bc(
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.int32).at[-1].set(BC_DIRICHLET),
        jnp.zeros_like(regular_face_geometry.x_area, dtype=jnp.float64).at[-1].set(phi_dirichlet_x[-1]),
    )
    if normalized_periodic_axes[0]:
        potential_face_bc = empty_face_bc
    # If we need the old Neumann potential wall condition again, restore the
    # commented-out Neumann phi block above and switch the solver back to a
    # mean-zero projection with Neumann phi.

    return FciDrbEBBoundaryConditions(
        density_face_bc=density_face_bc,
        density_cut_wall_bc=empty_cut_wall_bc,
        potential_face_bc=potential_face_bc,
        potential_cut_wall_bc=empty_cut_wall_bc,
        vorticity_face_bc=vorticity_face_bc,
        vorticity_cut_wall_bc=empty_cut_wall_bc,
        Te_face_bc=temperature_face_bc,
        Te_cut_wall_bc=empty_cut_wall_bc,
        Ti_face_bc=temperature_face_bc,
        Ti_cut_wall_bc=empty_cut_wall_bc,
        Vi_face_bc=vi_face_bc,
        Vi_cut_wall_bc=empty_cut_wall_bc,
        Ve_face_bc=ve_face_bc,
        Ve_cut_wall_bc=empty_cut_wall_bc,
    )


def test_outer_wall_sign_smoothing_reduces_flip_cells_and_preserves_far_sign() -> None:
    ny = 32
    nz = 2
    theta = jnp.arange(ny, dtype=jnp.float64) * (2.0 * jnp.pi / float(ny))
    hard_sign = jnp.broadcast_to(jnp.where(jnp.cos(theta) >= 0.0, 1.0, -1.0)[:, None], (ny, nz))

    smoothed_sign = _smoothed_outer_wall_sign(
        hard_sign,
        theta,
        WALL_SIGN_SMOOTHING_WIDTH_CELLS,
    )
    flip_mask = _wall_sign_flip_mask(hard_sign)
    far_indices = jnp.asarray([0, ny // 2], dtype=jnp.int32)

    assert np.all(np.abs(np.asarray(smoothed_sign[flip_mask])) < 0.25)
    assert np.all(np.abs(np.asarray(smoothed_sign[far_indices, :])) > 0.85)
    np.testing.assert_array_equal(
        np.sign(np.asarray(smoothed_sign[far_indices, :])),
        np.sign(np.asarray(hard_sign[far_indices, :])),
    )


def test_outer_wall_derivative_keep_mask_marks_periodic_flip_neighbors() -> None:
    hard_sign = jnp.asarray([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0], dtype=jnp.float64)[:, None]
    keep_mask = _outer_wall_derivative_keep_mask(hard_sign, width_cells=0.0)
    expected_smoothing_mask = np.asarray([True, False, False, True, True, False, False, True])[:, None]

    np.testing.assert_array_equal(np.logical_not(np.asarray(keep_mask)), expected_smoothing_mask)


def test_eb_boundary_conditions_with_wall_sign_smoothing_are_finite() -> None:
    geometry = _build_eb_blob_geometry((8, 32, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    face_reconstructor = CoordinateFaceValueReconstructor3D()
    normal_derivative_constructor = CoordinateNormalDerivativeConstructor3D.from_geometry(geometry)

    boundary_conditions = _build_eb_boundary_conditions(
        state,
        geometry,
        PERIODIC_AXES,
        CutWallGeometry3D.empty(),
        CutWallBC3D.empty(),
        face_reconstructor=face_reconstructor,
        normal_derivative_constructor=normal_derivative_constructor,
    )

    for face_bc in (
        boundary_conditions.Vi_face_bc,
        boundary_conditions.Ve_face_bc,
        boundary_conditions.density_face_bc,
        boundary_conditions.vorticity_face_bc,
        boundary_conditions.potential_face_bc,
    ):
        assert np.isfinite(np.asarray(face_bc.value_x[-1])).all()


def _test_eb_rhs_boundary_conditions(geometry: FciGeometry3D, state: FciDrbEBState) -> FciDrbEBBoundaryConditions:
    face_reconstructor = CoordinateFaceValueReconstructor3D()
    normal_derivative_constructor = CoordinateNormalDerivativeConstructor3D.from_geometry(geometry)
    return _build_eb_boundary_conditions(
        state,
        geometry,
        PERIODIC_AXES,
        CutWallGeometry3D.empty(),
        CutWallBC3D.empty(),
        face_reconstructor=face_reconstructor,
        normal_derivative_constructor=normal_derivative_constructor,
    )


def test_eb_boundary_conditions_use_shared_smoothed_outer_wall_sign() -> None:
    geometry = _build_eb_blob_geometry((8, 32, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    boundary_conditions = _test_eb_rhs_boundary_conditions(geometry, state)
    x_hard_sign, x_sheath_sign, outer_zero_sign_mask, _ = _outer_x_wall_sheath_sign_data(geometry)

    expected_ve_wall = np.where(np.asarray(outer_zero_sign_mask), 0.0, np.asarray(x_sheath_sign[-1]))
    expected_vi_wall = np.sqrt(2.0) * expected_ve_wall
    np.testing.assert_allclose(
        np.asarray(boundary_conditions.Ve_face_bc.value_x[-1]),
        expected_ve_wall,
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(boundary_conditions.Vi_face_bc.value_x[-1]),
        expected_vi_wall,
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    flip_mask = np.asarray(_wall_sign_flip_mask(x_hard_sign[-1]))
    assert np.any(flip_mask)
    assert np.max(np.abs(np.asarray(boundary_conditions.Ve_face_bc.value_x[-1])[flip_mask])) < 0.25


def test_eb_boundary_sheath_derivative_relations_are_masked_in_smoothing_region() -> None:
    geometry = _build_eb_blob_geometry((8, 32, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    boundary_conditions = _test_eb_rhs_boundary_conditions(geometry, state)
    _, _, _, outer_wall_derivative_keep_mask = _outer_x_wall_sheath_sign_data(geometry)
    blocked_mask = np.logical_not(np.asarray(outer_wall_derivative_keep_mask))

    assert np.any(blocked_mask)
    np.testing.assert_allclose(
        np.asarray(boundary_conditions.density_face_bc.value_x[-1])[blocked_mask],
        0.0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(boundary_conditions.vorticity_face_bc.value_x[-1])[blocked_mask],
        0.0,
        atol=1.0e-12,
    )


def test_eb_rhs_diffusion_only_zero_coefficients_returns_zero_rhs() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    boundary_conditions = _test_eb_rhs_boundary_conditions(geometry, state)
    parameters = FciDrbEBRhsParameters()
    cut_wall_geometry = CutWallGeometry3D.empty()
    cut_wall_bc = CutWallBC3D.empty()

    result = compute_fci_drb_eb_rhs(
        state,
        geometry=geometry,
        stencil_builder=local_stencil_builder,
        conservative_stencil_builder=conservative_stencil_builder,
        parameters=parameters,
        curvature_coefficients=jnp.zeros(geometry.shape + (3,), dtype=jnp.float64),
        density_face_bc=boundary_conditions.density_face_bc,
        potential_face_bc=boundary_conditions.potential_face_bc,
        vorticity_face_bc=boundary_conditions.vorticity_face_bc,
        electron_temperature_face_bc=boundary_conditions.Te_face_bc,
        ion_temperature_face_bc=boundary_conditions.Ti_face_bc,
        electron_velocity_parallel_face_bc=boundary_conditions.Ve_face_bc,
        ion_velocity_parallel_face_bc=boundary_conditions.Vi_face_bc,
        density_cut_wall_geometry=cut_wall_geometry,
        density_cut_wall_bc=boundary_conditions.density_cut_wall_bc,
        potential_cut_wall_geometry=cut_wall_geometry,
        potential_cut_wall_bc=boundary_conditions.potential_cut_wall_bc,
        vorticity_cut_wall_geometry=cut_wall_geometry,
        vorticity_cut_wall_bc=boundary_conditions.vorticity_cut_wall_bc,
        electron_temperature_cut_wall_geometry=cut_wall_geometry,
        electron_temperature_cut_wall_bc=boundary_conditions.Te_cut_wall_bc,
        ion_temperature_cut_wall_geometry=cut_wall_geometry,
        ion_temperature_cut_wall_bc=boundary_conditions.Ti_cut_wall_bc,
        electron_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        electron_velocity_parallel_cut_wall_bc=boundary_conditions.Ve_cut_wall_bc,
        ion_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        ion_velocity_parallel_cut_wall_bc=boundary_conditions.Vi_cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
        diffusion_only=True,
    )

    for field in (
        result.rhs.density,
        result.rhs.phi,
        result.rhs.Te,
        result.rhs.Ti,
        result.rhs.Vi,
        result.rhs.Ve,
        result.rhs.vorticity,
    ):
        np.testing.assert_allclose(np.asarray(field), 0.0, atol=0.0)


def test_eb_rhs_optional_sources_are_added_when_enabled() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    boundary_conditions = _test_eb_rhs_boundary_conditions(geometry, state)
    parameters = FciDrbEBRhsParameters()
    cut_wall_geometry = CutWallGeometry3D.empty()
    cut_wall_bc = CutWallBC3D.empty()
    density_source = jnp.full(geometry.shape, 0.125, dtype=jnp.float64)
    electron_temperature_source = jnp.full(geometry.shape, 0.25, dtype=jnp.float64)

    def _compute(
        *,
        density_source_value: jax.Array | None = None,
        electron_temperature_source_value: jax.Array | None = None,
    ) -> FciDrbEBRhsResult:
        return compute_fci_drb_eb_rhs(
            state,
            geometry=geometry,
            stencil_builder=local_stencil_builder,
            conservative_stencil_builder=conservative_stencil_builder,
            parameters=parameters,
            curvature_coefficients=jnp.zeros(geometry.shape + (3,), dtype=jnp.float64),
            density_face_bc=boundary_conditions.density_face_bc,
            potential_face_bc=boundary_conditions.potential_face_bc,
            vorticity_face_bc=boundary_conditions.vorticity_face_bc,
            electron_temperature_face_bc=boundary_conditions.Te_face_bc,
            ion_temperature_face_bc=boundary_conditions.Ti_face_bc,
            electron_velocity_parallel_face_bc=boundary_conditions.Ve_face_bc,
            ion_velocity_parallel_face_bc=boundary_conditions.Vi_face_bc,
            density_cut_wall_geometry=cut_wall_geometry,
            density_cut_wall_bc=boundary_conditions.density_cut_wall_bc,
            potential_cut_wall_geometry=cut_wall_geometry,
            potential_cut_wall_bc=boundary_conditions.potential_cut_wall_bc,
            vorticity_cut_wall_geometry=cut_wall_geometry,
            vorticity_cut_wall_bc=boundary_conditions.vorticity_cut_wall_bc,
            electron_temperature_cut_wall_geometry=cut_wall_geometry,
            electron_temperature_cut_wall_bc=boundary_conditions.Te_cut_wall_bc,
            ion_temperature_cut_wall_geometry=cut_wall_geometry,
            ion_temperature_cut_wall_bc=boundary_conditions.Ti_cut_wall_bc,
            electron_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
            electron_velocity_parallel_cut_wall_bc=boundary_conditions.Ve_cut_wall_bc,
            ion_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
            ion_velocity_parallel_cut_wall_bc=boundary_conditions.Vi_cut_wall_bc,
            periodic_axes=PERIODIC_AXES,
            density_source=density_source_value,
            electron_temperature_source=electron_temperature_source_value,
        )

    baseline = _compute()
    result = _compute(
        density_source_value=density_source,
        electron_temperature_source_value=electron_temperature_source,
    )

    np.testing.assert_allclose(np.asarray(result.rhs.density - baseline.rhs.density), np.asarray(density_source))
    np.testing.assert_allclose(np.asarray(result.rhs.Te - baseline.rhs.Te), np.asarray(electron_temperature_source))
    for result_field, baseline_field in (
        (result.rhs.phi, baseline.rhs.phi),
        (result.rhs.Ti, baseline.rhs.Ti),
        (result.rhs.Vi, baseline.rhs.Vi),
        (result.rhs.Ve, baseline.rhs.Ve),
        (result.rhs.vorticity, baseline.rhs.vorticity),
    ):
        np.testing.assert_allclose(np.asarray(result_field), np.asarray(baseline_field), atol=0.0)


def test_eb_rhs_density_parallel_term_uses_particle_flux() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    y = jnp.asarray(geometry.grid.y.centers, dtype=jnp.float64)[None, :, None]
    density = jnp.broadcast_to(1.0 + 0.1 * jnp.sin(y), geometry.shape)
    Ve = jnp.broadcast_to(0.3 + 0.2 * jnp.cos(y), geometry.shape)
    state = FciDrbEBState(
        density=density,
        phi=jnp.zeros(geometry.shape, dtype=jnp.float64),
        Te=jnp.ones(geometry.shape, dtype=jnp.float64),
        Ti=jnp.ones(geometry.shape, dtype=jnp.float64),
        Vi=jnp.zeros(geometry.shape, dtype=jnp.float64),
        Ve=Ve,
        vorticity=jnp.zeros(geometry.shape, dtype=jnp.float64),
    )
    face_bc = BoundaryFaceBC3D.empty(RegularFaceGeometry3D.unit(geometry))
    cut_wall_geometry = CutWallGeometry3D.empty()
    cut_wall_bc = CutWallBC3D.empty()

    result = compute_fci_drb_eb_rhs(
        state,
        geometry=geometry,
        stencil_builder=local_stencil_builder,
        conservative_stencil_builder=conservative_stencil_builder,
        parameters=FciDrbEBRhsParameters(),
        curvature_coefficients=jnp.zeros(geometry.shape + (3,), dtype=jnp.float64),
        density_face_bc=face_bc,
        potential_face_bc=face_bc,
        vorticity_face_bc=face_bc,
        electron_temperature_face_bc=face_bc,
        ion_temperature_face_bc=face_bc,
        electron_velocity_parallel_face_bc=face_bc,
        ion_velocity_parallel_face_bc=face_bc,
        density_cut_wall_geometry=cut_wall_geometry,
        density_cut_wall_bc=cut_wall_bc,
        potential_cut_wall_geometry=cut_wall_geometry,
        potential_cut_wall_bc=cut_wall_bc,
        vorticity_cut_wall_geometry=cut_wall_geometry,
        vorticity_cut_wall_bc=cut_wall_bc,
        electron_temperature_cut_wall_geometry=cut_wall_geometry,
        electron_temperature_cut_wall_bc=cut_wall_bc,
        ion_temperature_cut_wall_geometry=cut_wall_geometry,
        ion_temperature_cut_wall_bc=cut_wall_bc,
        electron_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        electron_velocity_parallel_cut_wall_bc=cut_wall_bc,
        ion_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        ion_velocity_parallel_cut_wall_bc=cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
    )

    particle_flux_stencil = local_stencil_builder(
        density * Ve,
        geometry,
        PERIODIC_AXES,
        face_bc,
        cut_wall_geometry,
        cut_wall_bc,
    )
    ve_stencil = local_stencil_builder(
        Ve,
        geometry,
        PERIODIC_AXES,
        face_bc,
        cut_wall_geometry,
        cut_wall_bc,
    )
    expected_density_rhs = -grad_parallel_op_direct(particle_flux_stencil, geometry)
    old_linearized_rhs = -grad_parallel_op_direct(ve_stencil, geometry)

    np.testing.assert_allclose(np.asarray(result.rhs.density), np.asarray(expected_density_rhs), rtol=1.0e-12, atol=1.0e-12)
    assert np.max(np.abs(np.asarray(expected_density_rhs - old_linearized_rhs))) > 1.0e-6


def test_eb_rhs_diffusion_only_uses_separate_ti_boundary_conditions() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    state = FciDrbEBState(
        density=jnp.ones(geometry.shape, dtype=jnp.float64),
        phi=jnp.zeros(geometry.shape, dtype=jnp.float64),
        Te=jnp.ones(geometry.shape, dtype=jnp.float64),
        Ti=jnp.ones(geometry.shape, dtype=jnp.float64),
        Vi=jnp.zeros(geometry.shape, dtype=jnp.float64),
        Ve=jnp.zeros(geometry.shape, dtype=jnp.float64),
        vorticity=jnp.zeros(geometry.shape, dtype=jnp.float64),
    )
    face_bc = BoundaryFaceBC3D.empty(RegularFaceGeometry3D.unit(geometry))
    ti_face_bc = face_bc.replace(
        kind_x=face_bc.kind_x.at[-1].set(jnp.full_like(face_bc.kind_x[-1], BC_DIRICHLET)),
        value_x=face_bc.value_x.at[-1].set(jnp.full_like(face_bc.value_x[-1], 2.0)),
        mask_x=face_bc.mask_x.at[-1].set(jnp.ones_like(face_bc.mask_x[-1], dtype=bool)),
    )
    cut_wall_geometry = CutWallGeometry3D.empty()
    cut_wall_bc = CutWallBC3D.empty()
    parameters = FciDrbEBRhsParameters(ion_temperature_D_perp=1.0e-4)

    result = compute_fci_drb_eb_rhs(
        state,
        geometry=geometry,
        stencil_builder=local_stencil_builder,
        conservative_stencil_builder=conservative_stencil_builder,
        parameters=parameters,
        curvature_coefficients=jnp.zeros(geometry.shape + (3,), dtype=jnp.float64),
        density_face_bc=face_bc,
        potential_face_bc=face_bc,
        vorticity_face_bc=face_bc,
        electron_temperature_face_bc=face_bc,
        ion_temperature_face_bc=ti_face_bc,
        electron_velocity_parallel_face_bc=face_bc,
        ion_velocity_parallel_face_bc=face_bc,
        density_cut_wall_geometry=cut_wall_geometry,
        density_cut_wall_bc=cut_wall_bc,
        potential_cut_wall_geometry=cut_wall_geometry,
        potential_cut_wall_bc=cut_wall_bc,
        vorticity_cut_wall_geometry=cut_wall_geometry,
        vorticity_cut_wall_bc=cut_wall_bc,
        electron_temperature_cut_wall_geometry=cut_wall_geometry,
        electron_temperature_cut_wall_bc=cut_wall_bc,
        ion_temperature_cut_wall_geometry=cut_wall_geometry,
        ion_temperature_cut_wall_bc=cut_wall_bc,
        electron_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        electron_velocity_parallel_cut_wall_bc=cut_wall_bc,
        ion_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        ion_velocity_parallel_cut_wall_bc=cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
        diffusion_only=True,
    )
    ti_conservative_stencil = conservative_stencil_builder(
        state.Ti,
        geometry,
        PERIODIC_AXES,
        ti_face_bc,
    )
    expected_ti_rhs = parameters.ion_temperature_D_perp * perp_laplacian_conservative_op(
        ti_conservative_stencil,
        geometry,
        face_bc=ti_face_bc,
        cut_wall_geometry=cut_wall_geometry,
        cut_wall_bc=cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
    )

    np.testing.assert_allclose(np.asarray(result.rhs.Ti), np.asarray(expected_ti_rhs), rtol=1.0e-12, atol=1.0e-12)
    assert np.max(np.abs(np.asarray(result.rhs.Ti))) > 0.0
    np.testing.assert_allclose(np.asarray(result.rhs.Te), 0.0, atol=0.0)


def test_eb_rhs_optional_sources_are_ignored_in_diffusion_only() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    boundary_conditions = _test_eb_rhs_boundary_conditions(geometry, state)
    parameters = FciDrbEBRhsParameters()
    cut_wall_geometry = CutWallGeometry3D.empty()
    cut_wall_bc = CutWallBC3D.empty()
    density_source = jnp.full(geometry.shape, 0.125, dtype=jnp.float64)
    electron_temperature_source = jnp.full(geometry.shape, 0.25, dtype=jnp.float64)

    result = compute_fci_drb_eb_rhs(
        state,
        geometry=geometry,
        stencil_builder=local_stencil_builder,
        conservative_stencil_builder=conservative_stencil_builder,
        parameters=parameters,
        curvature_coefficients=jnp.zeros(geometry.shape + (3,), dtype=jnp.float64),
        density_face_bc=boundary_conditions.density_face_bc,
        potential_face_bc=boundary_conditions.potential_face_bc,
        vorticity_face_bc=boundary_conditions.vorticity_face_bc,
        electron_temperature_face_bc=boundary_conditions.Te_face_bc,
        ion_temperature_face_bc=boundary_conditions.Ti_face_bc,
        electron_velocity_parallel_face_bc=boundary_conditions.Ve_face_bc,
        ion_velocity_parallel_face_bc=boundary_conditions.Vi_face_bc,
        density_cut_wall_geometry=cut_wall_geometry,
        density_cut_wall_bc=boundary_conditions.density_cut_wall_bc,
        potential_cut_wall_geometry=cut_wall_geometry,
        potential_cut_wall_bc=boundary_conditions.potential_cut_wall_bc,
        vorticity_cut_wall_geometry=cut_wall_geometry,
        vorticity_cut_wall_bc=boundary_conditions.vorticity_cut_wall_bc,
        electron_temperature_cut_wall_geometry=cut_wall_geometry,
        electron_temperature_cut_wall_bc=boundary_conditions.Te_cut_wall_bc,
        ion_temperature_cut_wall_geometry=cut_wall_geometry,
        ion_temperature_cut_wall_bc=boundary_conditions.Ti_cut_wall_bc,
        electron_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        electron_velocity_parallel_cut_wall_bc=boundary_conditions.Ve_cut_wall_bc,
        ion_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        ion_velocity_parallel_cut_wall_bc=boundary_conditions.Vi_cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
        diffusion_only=True,
        density_source=density_source,
        electron_temperature_source=electron_temperature_source,
    )

    for field in (
        result.rhs.density,
        result.rhs.phi,
        result.rhs.Te,
        result.rhs.Ti,
        result.rhs.Vi,
        result.rhs.Ve,
        result.rhs.vorticity,
    ):
        np.testing.assert_allclose(np.asarray(field), 0.0, atol=0.0)


def test_eb_rhs_diffusion_only_density_perp_matches_direct_laplacian() -> None:
    geometry = _build_eb_blob_geometry((8, 16, 8), construct_fci_maps=False)
    state = _build_eb_blob_initial_state(geometry)
    boundary_conditions = _test_eb_rhs_boundary_conditions(geometry, state)
    parameters = FciDrbEBRhsParameters(density_D_perp=1.0e-4)
    cut_wall_geometry = CutWallGeometry3D.empty()
    cut_wall_bc = CutWallBC3D.empty()

    result = compute_fci_drb_eb_rhs(
        state,
        geometry=geometry,
        stencil_builder=local_stencil_builder,
        conservative_stencil_builder=conservative_stencil_builder,
        parameters=parameters,
        curvature_coefficients=jnp.zeros(geometry.shape + (3,), dtype=jnp.float64),
        density_face_bc=boundary_conditions.density_face_bc,
        potential_face_bc=boundary_conditions.potential_face_bc,
        vorticity_face_bc=boundary_conditions.vorticity_face_bc,
        electron_temperature_face_bc=boundary_conditions.Te_face_bc,
        ion_temperature_face_bc=boundary_conditions.Ti_face_bc,
        electron_velocity_parallel_face_bc=boundary_conditions.Ve_face_bc,
        ion_velocity_parallel_face_bc=boundary_conditions.Vi_face_bc,
        density_cut_wall_geometry=cut_wall_geometry,
        density_cut_wall_bc=boundary_conditions.density_cut_wall_bc,
        potential_cut_wall_geometry=cut_wall_geometry,
        potential_cut_wall_bc=boundary_conditions.potential_cut_wall_bc,
        vorticity_cut_wall_geometry=cut_wall_geometry,
        vorticity_cut_wall_bc=boundary_conditions.vorticity_cut_wall_bc,
        electron_temperature_cut_wall_geometry=cut_wall_geometry,
        electron_temperature_cut_wall_bc=boundary_conditions.Te_cut_wall_bc,
        ion_temperature_cut_wall_geometry=cut_wall_geometry,
        ion_temperature_cut_wall_bc=boundary_conditions.Ti_cut_wall_bc,
        electron_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        electron_velocity_parallel_cut_wall_bc=boundary_conditions.Ve_cut_wall_bc,
        ion_velocity_parallel_cut_wall_geometry=cut_wall_geometry,
        ion_velocity_parallel_cut_wall_bc=boundary_conditions.Vi_cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
        diffusion_only=True,
    )
    density_conservative_stencil = conservative_stencil_builder(
        state.density,
        geometry,
        PERIODIC_AXES,
        boundary_conditions.density_face_bc,
    )
    expected_density_rhs = parameters.density_D_perp * perp_laplacian_conservative_op(
        density_conservative_stencil,
        geometry,
        face_bc=boundary_conditions.density_face_bc,
        cut_wall_geometry=cut_wall_geometry,
        cut_wall_bc=boundary_conditions.density_cut_wall_bc,
        periodic_axes=PERIODIC_AXES,
    )

    np.testing.assert_allclose(np.asarray(result.rhs.density), np.asarray(expected_density_rhs))
    assert np.max(np.abs(np.asarray(result.rhs.density))) > 0.0
    for field in (result.rhs.phi, result.rhs.Te, result.rhs.Ti, result.rhs.Vi, result.rhs.Ve, result.rhs.vorticity):
        np.testing.assert_allclose(np.asarray(field), 0.0, atol=0.0)
