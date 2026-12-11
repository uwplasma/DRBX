from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, PartitionSpec as P

from drbx.fci_braginskii.geometry import fci_geometry as halo_geometry
from drbx.fci_braginskii.native import fci_boundaries, fci_halo, fci_helpers
from drbx.fci_braginskii.geometry.fci_geometry import (
    FCI_DEP_CUT_WALL,
    FCI_DEP_FIELD_INTERIOR,
    FCI_DEP_INVALID,
    FCI_DEP_PHYSICAL_BOUNDARY,
    HaloLayout3D,
    LocalCoordinateStencilDependencyMap3D,
    LocalCoordinateStencilLocalDependencyTable,
    LocalCoordinateStencilRemoteDependencyTable,
    LocalDomain3D,
    LocalFciDirectionMap,
    LocalFciLocalDependencyTable,
    LocalFciRemoteDependencyTable,
    StencilBuilderContext,
    build_local_coordinate_stencil_dependency_map_from_cut_wall_geometry,
)
from drbx.fci_braginskii.native.fci_boundaries import (
    BC_DIRICHLET,
    BC_NEUMANN,
    LocalBoundaryConditionBuilder,
    LocalBoundaryData3D,
    LocalBoundaryFaceBC3D,
    LocalBoundaryPreparation3D,
    LocalBoundaryRemoteDependencyTable,
    LocalCutWallBC3D,
    LocalCutWallGeometry3D,
)
from drbx.fci_braginskii.native.fci_halo import (
    accumulate_halo_contributions_to_owned,
    GhostFillWeights1D,
    HaloExchange3D,
    LocalHaloClosure3D,
    LocalPeriodicTopologyRule3D,
    LocalStateAndBoundaryPreparer3D,
    PhysicalGhostCellFiller3D,
    PreparedLocalState3D,
    RemoteBoundaryDependencyExchange,
    RemoteFciDependencyExchange,
    RemoteLocalStencilDependencyExchange,
    TopologyHaloFiller3D,
)
from drbx.fci_braginskii.native.fci_model import FciFieldBundle, FciModelState

from tests.sharded_inputs import stack_on_devices
from tests.test_fci_halo_cases import (
    HaloBackend,
    make_cut_wall_value_reconstructor,
    make_domain,
    test_halo_exchange_static_config_roundtrips_through_pytree,
    test_local_domain_mesh_axis_names_roundtrip_and_runtime_helpers,
    test_local_domain_runtime_side_ownership_uses_spmd_index,
    test_local_periodic_topology_rule_fills_only_undecomposed_periodic_faces,
    test_local_physical_side_mask_respects_side_kind,
    test_physical_ghost_filler_uses_axis_specific_dynamic_bc,
    test_polar_axis_regular_rule_exchanges_theta_shards,
    test_radial_axis_regular_scalar_rule_rolls_theta_and_preserves_edges,
    test_shard_side_kinds_default_and_describe_global_boundaries,
    test_single_shard_exchange_preserves_input,
    test_stencil_builder_context_accepts_local_cut_wall_objects,
    test_topology_halo_filler_applies_rules_in_order_and_roundtrips,
    test_two_shard_nonperiodic_exchange_fills_only_internal_faces,
)


_domain = partial(make_domain, halo_geometry)
_local_cut_wall_value_reconstructor = partial(
    make_cut_wall_value_reconstructor, fci_boundaries.LocalCutWallValueReconstructor3D
)


@pytest.fixture(scope="module")
def halo_backend() -> HaloBackend:
    return HaloBackend(halo_geometry, fci_boundaries, fci_halo, fci_helpers)


# Minimal multi-field model state for halo-injection tests.
@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _TwoFieldState(FciModelState):
    density: jax.Array
    v_parallel: jax.Array
    density_background: jax.Array


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _TwoFieldFaceBCBundle(FciFieldBundle):
    density: LocalBoundaryFaceBC3D
    v_parallel: LocalBoundaryFaceBC3D
    density_background: LocalBoundaryFaceBC3D


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _TwoFieldBoundaryDependencyBundle(FciFieldBundle):
    density: object
    v_parallel: object
    density_background: object


def _boundary_remote_table(
    *,
    dependency_kind: int = FCI_DEP_FIELD_INTERIOR,
    active: bool = True,
    source: tuple[int, int, int] = (1, 1, 1),
) -> LocalBoundaryRemoteDependencyTable:
    return LocalBoundaryRemoteDependencyTable(
        request_active=jnp.array([active], dtype=bool),
        request_dependency_kind=jnp.array([dependency_kind], dtype=jnp.int32),
        request_source_global_i=jnp.zeros((1,), dtype=jnp.int32),
        request_source_global_j=jnp.zeros((1,), dtype=jnp.int32),
        request_source_global_k=jnp.zeros((1,), dtype=jnp.int32),
        request_source_shard_index=jnp.zeros((1, 3), dtype=jnp.int32),
        request_source_shard_linear=jnp.zeros((1,), dtype=jnp.int32),
        request_source_owner_local_i=jnp.array([source[0]], dtype=jnp.int32),
        request_source_owner_local_j=jnp.array([source[1]], dtype=jnp.int32),
        request_source_owner_local_k=jnp.array([source[2]], dtype=jnp.int32),
        request_value_slot=jnp.zeros((1,), dtype=jnp.int32),
    )


def test_local_periodic_rule_wraps_two_axis_corner_with_halo_width_two() -> None:
    """Full-slab periodic stages carry the first wrapped axis through the next."""
    domain = _domain(
        owned_shape=(3, 4, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(True, True, False),
        halo_width=2,
    )
    layout = domain.layout
    h = layout.halo_width
    field = jnp.full(layout.cell_halo_shape, -987.0)
    owned = (
        100.0 * jnp.arange(3, dtype=jnp.float64)[:, None, None]
        + 10.0 * jnp.arange(4, dtype=jnp.float64)[None, :, None]
        + jnp.arange(2, dtype=jnp.float64)[None, None, :]
    )
    field = field.at[layout.owned_slices_cell].set(owned)

    filled = LocalPeriodicTopologyRule3D()(field, domain)
    expected = owned[jnp.array([1, 2, 0, 1, 2, 0, 1]), :, :]
    expected = expected[:, jnp.array([2, 3, 0, 1, 2, 3, 0, 1]), :]

    # This includes all four x/y corners and proves each width-two layer is
    # sourced from the doubly wrapped owned cell, not an input halo sentinel.
    assert jnp.array_equal(filled[:, :, h : h + 2], expected)
    assert jnp.all(filled[:, :, 0] == -987.0)


@pytest.mark.skipif(
    jax.local_device_count() < 4,
    reason="requires four local devices for a 2x2 staged collective exchange",
)
def test_two_by_two_exchange_propagates_internal_edge_corner_with_halo_width_two() -> None:
    """The y stage propagates the x halo, so an internal 2x2 corner is valid."""
    owned_shape = (3, 3, 2)
    domain = _domain(
        owned_shape=owned_shape,
        shard_counts=(2, 2, 1),
        periodic_axes=(False, False, False),
        halo_width=2,
        mesh_axis_names=("x", "y", None),
    )
    layout = domain.layout
    h = layout.halo_width
    exchange = HaloExchange3D(exchange_axes=(True, True, False))

    def make_field(shard_x: int, shard_y: int) -> jax.Array:
        field = jnp.full(layout.cell_halo_shape, -321.0)
        owned = (
            1000.0 * shard_x
            + 100.0 * shard_y
            + 10.0 * jnp.arange(owned_shape[0], dtype=jnp.float64)[:, None, None]
            + 2.0 * jnp.arange(owned_shape[1], dtype=jnp.float64)[None, :, None]
            + jnp.arange(owned_shape[2], dtype=jnp.float64)[None, None, :]
        )
        return field.at[layout.owned_slices_cell].set(owned)

    halo_shape = layout.cell_halo_shape
    fields = jnp.full((2 * halo_shape[0], 2 * halo_shape[1], halo_shape[2]), -321.0)
    for shard_x in range(2):
        for shard_y in range(2):
            fields = fields.at[
                shard_x * halo_shape[0] : (shard_x + 1) * halo_shape[0],
                shard_y * halo_shape[1] : (shard_y + 1) * halo_shape[1],
                :,
            ].set(make_field(shard_x, shard_y))

    mesh = Mesh(np.asarray(jax.local_devices()[:4]).reshape((2, 2)), ("x", "y"))
    exchanged = jax.shard_map(
        lambda field: exchange(field, domain),
        mesh=mesh,
        in_specs=P("x", "y", None),
        out_specs=P("x", "y", None),
        check_vma=False,
    )(fields)

    def local(array: jax.Array, shard_x: int, shard_y: int) -> jax.Array:
        return array[
            shard_x * halo_shape[0] : (shard_x + 1) * halo_shape[0],
            shard_y * halo_shape[1] : (shard_y + 1) * halo_shape[1],
            :,
        ]

    lower_x, upper_x = slice(0, h), slice(h + owned_shape[0], h + owned_shape[0] + h)
    lower_y, upper_y = slice(0, h), slice(h + owned_shape[1], h + owned_shape[1] + h)
    owned_x, owned_y, owned_z = layout.owned_slices_cell
    # Each 2x2 shard has one inward x/y corner.  Check all width-two layers
    # against the appropriate diagonal shard's owned slab.
    assert jnp.array_equal(
        local(exchanged, 0, 0)[upper_x, upper_y, owned_z],
        local(fields, 1, 1)[owned_x.start : owned_x.start + h, owned_y.start : owned_y.start + h, owned_z],
    )
    assert jnp.array_equal(
        local(exchanged, 0, 1)[upper_x, lower_y, owned_z],
        local(fields, 1, 0)[owned_x.start : owned_x.start + h, owned_y.stop - h : owned_y.stop, owned_z],
    )
    assert jnp.array_equal(
        local(exchanged, 1, 0)[lower_x, upper_y, owned_z],
        local(fields, 0, 1)[owned_x.stop - h : owned_x.stop, owned_y.start : owned_y.start + h, owned_z],
    )
    assert jnp.array_equal(
        local(exchanged, 1, 1)[lower_x, lower_y, owned_z],
        local(fields, 0, 0)[owned_x.stop - h : owned_x.stop, owned_y.stop - h : owned_y.stop, owned_z],
    )


def _linear_dirichlet_ghost_filler() -> PhysicalGhostCellFiller3D:
    dirichlet = GhostFillWeights1D(
        owned_weights=jnp.array([[-1.0]], dtype=jnp.float64),
        bc_weights=jnp.array([2.0], dtype=jnp.float64),
    )
    neutral = GhostFillWeights1D(
        owned_weights=jnp.array([[1.0]], dtype=jnp.float64),
        bc_weights=jnp.array([0.0], dtype=jnp.float64),
    )
    return PhysicalGhostCellFiller3D(
        dirichlet=(dirichlet, dirichlet, dirichlet),
        neumann_lower=(neutral, neutral, neutral),
        neumann_upper=(neutral, neutral, neutral),
    )


def _linear_sum_face_bc(domain: LocalDomain3D) -> LocalBoundaryFaceBC3D:
    layout = domain.layout
    nx, ny, nz = layout.owned_shape
    x_centers = jnp.arange(nx, dtype=jnp.float64) + 0.5
    y_centers = jnp.arange(ny, dtype=jnp.float64) + 0.5
    z_centers = jnp.arange(nz, dtype=jnp.float64) + 0.5
    bc = LocalBoundaryFaceBC3D.empty(layout)

    value_x = bc.value_x
    value_x = value_x.at[0].set(
        y_centers[:, None] + z_centers[None, :]
    )
    value_x = value_x.at[-1].set(
        float(nx) + y_centers[:, None] + z_centers[None, :]
    )
    value_y = bc.value_y
    value_y = value_y.at[:, 0, :].set(
        x_centers[:, None] + z_centers[None, :]
    )
    value_y = value_y.at[:, -1, :].set(
        x_centers[:, None] + float(ny) + z_centers[None, :]
    )
    value_z = bc.value_z
    value_z = value_z.at[:, :, 0].set(
        x_centers[:, None] + y_centers[None, :]
    )
    value_z = value_z.at[:, :, -1].set(
        x_centers[:, None] + y_centers[None, :] + float(nz)
    )
    return replace(
        bc,
        kind_x=bc.kind_x.at[0].set(BC_DIRICHLET).at[-1].set(BC_DIRICHLET),
        kind_y=bc.kind_y.at[:, 0, :].set(BC_DIRICHLET).at[:, -1, :].set(
            BC_DIRICHLET
        ),
        kind_z=bc.kind_z.at[:, :, 0].set(BC_DIRICHLET).at[:, :, -1].set(
            BC_DIRICHLET
        ),
        value_x=value_x,
        value_y=value_y,
        value_z=value_z,
        mask_x=bc.mask_x.at[0].set(True).at[-1].set(True),
        mask_y=bc.mask_y.at[:, 0, :].set(True).at[:, -1, :].set(True),
        mask_z=bc.mask_z.at[:, :, 0].set(True).at[:, :, -1].set(True),
    )


def test_local_halo_closure_propagates_physical_faces_through_periodic_corners() -> None:
    domain = _domain(
        owned_shape=(3, 4, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, True, False),
    )
    layout = domain.layout
    x = jnp.arange(3, dtype=jnp.float64)[:, None, None] + 0.5
    y = jnp.arange(4, dtype=jnp.float64)[None, :, None] + 0.5
    z = jnp.arange(2, dtype=jnp.float64)[None, None, :] + 0.5
    field = jnp.full(layout.cell_halo_shape, -99.0)
    field = field.at[layout.owned_slices_cell].set(x + y + z)

    closed = LocalHaloClosure3D(
        physical_ghost_filler=_linear_dirichlet_ghost_filler(),
        topology_filler=TopologyHaloFiller3D(
            rules=(LocalPeriodicTopologyRule3D(),)
        ),
    )(field, domain, _linear_sum_face_bc(domain))

    h = layout.halo_width
    assert jnp.allclose(
        closed[0, 0, h : h + 2],
        closed[0, h + 3, h : h + 2],
    )
    assert jnp.allclose(
        closed[0, h + 4, h : h + 2],
        closed[0, h, h : h + 2],
    )


def test_local_halo_closure_fills_physical_edges_and_corners_by_codimension() -> None:
    owned_shape = (3, 4, 2)
    domain = _domain(
        owned_shape=owned_shape,
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    x = jnp.arange(owned_shape[0], dtype=jnp.float64)[:, None, None] + 0.5
    y = jnp.arange(owned_shape[1], dtype=jnp.float64)[None, :, None] + 0.5
    z = jnp.arange(owned_shape[2], dtype=jnp.float64)[None, None, :] + 0.5
    field = jnp.full(layout.cell_halo_shape, -99.0)
    field = field.at[layout.owned_slices_cell].set(x + y + z)

    closed = LocalHaloClosure3D(
        physical_ghost_filler=_linear_dirichlet_ghost_filler(),
    )(field, domain, _linear_sum_face_bc(domain))

    halo_coordinates = [
        jnp.arange(-0.5, extent + 0.5 + 1.0e-12, 1.0)
        for extent in owned_shape
    ]
    exact = (
        halo_coordinates[0][:, None, None]
        + halo_coordinates[1][None, :, None]
        + halo_coordinates[2][None, None, :]
    )
    assert jnp.allclose(closed, exact)


def test_local_state_and_boundary_preparer_wires_field_bundles() -> None:
    domain = _domain(
        owned_shape=(2, 3, 4),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    state_owned = _TwoFieldState(
        density=jnp.ones(layout.owned_shape),
        v_parallel=2.0 * jnp.ones(layout.owned_shape),
        density_background=3.0 * jnp.ones(layout.owned_shape),
    )
    face_bc = _TwoFieldFaceBCBundle(
        density=LocalBoundaryFaceBC3D.empty(layout),
        v_parallel=LocalBoundaryFaceBC3D.empty(layout),
        density_background=LocalBoundaryFaceBC3D.empty(layout),
    )

    def weights() -> GhostFillWeights1D:
        return GhostFillWeights1D(
            owned_weights=jnp.array([[1.0]]),
            bc_weights=jnp.array([0.0]),
        )

    weight_axes = (weights(), weights(), weights())
    ghost_filler = PhysicalGhostCellFiller3D(
        dirichlet=weight_axes,
        neumann_lower=weight_axes,
        neumann_upper=weight_axes,
    )
    builder = LocalBoundaryConditionBuilder(
        prepare_fn=lambda state, geometry, domain, cut_wall_geometry: LocalBoundaryPreparation3D(
            local_data=LocalBoundaryData3D(face_bc=face_bc)
        ),
        finalize_fn=lambda preparation, remote_values, state, geometry, domain, cut_wall_geometry: preparation.local_data,
    )
    preparer = LocalStateAndBoundaryPreparer3D(
        boundary_builder=builder,
        physical_ghost_filler=ghost_filler,
    )

    prepared = preparer(state_owned, geometry=None, domain=domain)
    assert isinstance(prepared, PreparedLocalState3D)
    assert type(prepared.state_halo) is type(state_owned)
    prepared.state_halo.assert_field_shape(layout.cell_halo_shape)
    assert prepared.boundary_data.face_bc is face_bc
    for name in state_owned.field_names():
        assert jnp.array_equal(
            getattr(prepared.state_halo, name)[layout.owned_slices_cell],
            getattr(state_owned, name),
        )


def test_remote_boundary_dependency_exchange_single_shard_field_values() -> None:
    domain = _domain(
        owned_shape=(2, 2, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    field = jnp.arange(
        jnp.prod(jnp.asarray(layout.cell_halo_shape)),
        dtype=jnp.float64,
    ).reshape(layout.cell_halo_shape)
    state_halo = _TwoFieldState(
        density=field,
        v_parallel=2.0 * field,
        density_background=3.0 * field,
    )
    dependencies = _TwoFieldBoundaryDependencyBundle(
        density=_boundary_remote_table(source=(2, 1, 1)),
        v_parallel=LocalBoundaryRemoteDependencyTable.empty(),
        density_background=_boundary_remote_table(
            dependency_kind=FCI_DEP_INVALID,
            active=False,
        ),
    )

    values = RemoteBoundaryDependencyExchange()(
        state_halo_pre_bc=state_halo,
        dependencies=dependencies,
        domain=domain,
    )

    assert jnp.allclose(values.density, jnp.array([field[2, 1, 1]]))
    assert values.v_parallel.shape == (0,)
    assert jnp.allclose(values.density_background, jnp.array([0.0]))


def test_remote_boundary_dependency_exchange_rejects_pre_ghost_cut_wall_requests() -> None:
    domain = _domain(
        owned_shape=(1, 1, 1),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    state_halo = _TwoFieldState(
        density=jnp.zeros(layout.cell_halo_shape),
        v_parallel=jnp.zeros(layout.cell_halo_shape),
        density_background=jnp.zeros(layout.cell_halo_shape),
    )
    dependencies = _TwoFieldBoundaryDependencyBundle(
        density=_boundary_remote_table(dependency_kind=FCI_DEP_CUT_WALL),
        v_parallel=LocalBoundaryRemoteDependencyTable.empty(),
        density_background=LocalBoundaryRemoteDependencyTable.empty(),
    )

    with pytest.raises(ValueError, match="FCI_DEP_FIELD_INTERIOR"):
        RemoteBoundaryDependencyExchange()(
            state_halo_pre_bc=state_halo,
            dependencies=dependencies,
            domain=domain,
        )


def test_local_state_and_boundary_preparer_requires_exchange_for_remote_boundary_requests() -> None:
    domain = _domain(
        owned_shape=(1, 1, 1),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    state_owned = _TwoFieldState(
        density=jnp.ones(layout.owned_shape),
        v_parallel=jnp.ones(layout.owned_shape),
        density_background=jnp.ones(layout.owned_shape),
    )

    def weights() -> GhostFillWeights1D:
        return GhostFillWeights1D(
            owned_weights=jnp.array([[1.0]]),
            bc_weights=jnp.array([0.0]),
        )

    weight_axes = (weights(), weights(), weights())
    preparer = LocalStateAndBoundaryPreparer3D(
        boundary_builder=LocalBoundaryConditionBuilder(
            prepare_fn=lambda state, geometry, domain, cut_wall_geometry: LocalBoundaryPreparation3D(
                remote_dependencies=_TwoFieldBoundaryDependencyBundle(
                    density=_boundary_remote_table(),
                    v_parallel=LocalBoundaryRemoteDependencyTable.empty(),
                    density_background=LocalBoundaryRemoteDependencyTable.empty(),
                )
            ),
            finalize_fn=lambda preparation, remote_values, state, geometry, domain, cut_wall_geometry: LocalBoundaryData3D(),
        ),
        physical_ghost_filler=PhysicalGhostCellFiller3D(
            dirichlet=weight_axes,
            neumann_lower=weight_axes,
            neumann_upper=weight_axes,
        ),
    )

    with pytest.raises(ValueError, match="boundary_dependency_exchange"):
        preparer(state_owned, geometry=None, domain=domain)


def test_local_state_and_boundary_preparer_finalizes_remote_boundary_values_before_ghost_fill() -> None:
    domain = _domain(
        owned_shape=(2, 1, 1),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    state_owned = _TwoFieldState(
        density=jnp.array([[[9.0]], [[11.0]]], dtype=jnp.float64),
        v_parallel=jnp.ones(layout.owned_shape),
        density_background=jnp.ones(layout.owned_shape),
    )

    def weights(*, bc_weight: float) -> GhostFillWeights1D:
        return GhostFillWeights1D(
            owned_weights=jnp.array([[0.0]]),
            bc_weights=jnp.array([bc_weight]),
        )

    def finalize(
        preparation,
        remote_values,
        state,
        geometry,
        domain,
        cut_wall_geometry,
    ) -> LocalBoundaryData3D:
        del preparation, state, geometry, cut_wall_geometry
        density_face = LocalBoundaryFaceBC3D.empty(domain.layout)
        kind_x = density_face.kind_x.at[0, :, :].set(BC_DIRICHLET)
        value_x = density_face.value_x.at[0, :, :].set(remote_values.density[0])
        mask_x = density_face.mask_x.at[0, :, :].set(True)
        density_face = replace(
            density_face,
            kind_x=kind_x,
            value_x=value_x,
            mask_x=mask_x,
        )
        return LocalBoundaryData3D(
            face_bc=_TwoFieldFaceBCBundle(
                density=density_face,
                v_parallel=LocalBoundaryFaceBC3D.empty(domain.layout),
                density_background=LocalBoundaryFaceBC3D.empty(domain.layout),
            )
        )

    weight_axes = (
        weights(bc_weight=1.0),
        weights(bc_weight=1.0),
        weights(bc_weight=1.0),
    )
    preparer = LocalStateAndBoundaryPreparer3D(
        boundary_builder=LocalBoundaryConditionBuilder(
            prepare_fn=lambda state, geometry, domain, cut_wall_geometry: LocalBoundaryPreparation3D(
                remote_dependencies=_TwoFieldBoundaryDependencyBundle(
                    density=_boundary_remote_table(source=(1, 1, 1)),
                    v_parallel=LocalBoundaryRemoteDependencyTable.empty(),
                    density_background=LocalBoundaryRemoteDependencyTable.empty(),
                )
            ),
            finalize_fn=finalize,
        ),
        physical_ghost_filler=PhysicalGhostCellFiller3D(
            dirichlet=weight_axes,
            neumann_lower=weight_axes,
            neumann_upper=weight_axes,
        ),
        boundary_dependency_exchange=RemoteBoundaryDependencyExchange(),
    )

    prepared = preparer(state_owned, geometry=None, domain=domain)

    assert jnp.allclose(prepared.state_halo.density[0, 1, 1], 9.0)


def _local_cut_wall_geometry(
    *,
    owner_i: jnp.ndarray,
    owner_j: jnp.ndarray,
    owner_k: jnp.ndarray,
    distance: jnp.ndarray,
    active: jnp.ndarray,
    stencil_axis: jnp.ndarray | None = None,
    stencil_side: jnp.ndarray | None = None,
    stencil_distance: jnp.ndarray | None = None,
) -> LocalCutWallGeometry3D:
    max_wall_faces = int(owner_i.size)
    zeros3 = (max_wall_faces, 3)
    zeros33 = (max_wall_faces, 3, 3)
    kwargs = {}
    if stencil_axis is not None:
        kwargs["stencil_axis"] = stencil_axis
    if stencil_side is not None:
        kwargs["stencil_side"] = stencil_side
    if stencil_distance is not None:
        kwargs["stencil_distance"] = stencil_distance
    return LocalCutWallGeometry3D(
        owner_i=owner_i,
        owner_j=owner_j,
        owner_k=owner_k,
        center=jnp.zeros(zeros3, dtype=jnp.float64),
        normal_contra=jnp.zeros(zeros3, dtype=jnp.float64),
        area_covector=jnp.zeros(zeros3, dtype=jnp.float64),
        distance=distance,
        J=jnp.ones((max_wall_faces,), dtype=jnp.float64),
        g_contra=jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), zeros33),
        g_cov=jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), zeros33),
        B_contra=jnp.zeros(zeros3, dtype=jnp.float64),
        Bmag=jnp.ones((max_wall_faces,), dtype=jnp.float64),
        sign=jnp.ones((max_wall_faces,), dtype=jnp.float64),
        active=active,
        max_wall_faces=max_wall_faces,
        **kwargs,
    )


def test_local_cut_wall_geometry_stencil_metadata_defaults_and_roundtrips() -> None:
    geom = _local_cut_wall_geometry(
        owner_i=jnp.array([0, 1], dtype=jnp.int32),
        owner_j=jnp.array([0, 0], dtype=jnp.int32),
        owner_k=jnp.array([0, 1], dtype=jnp.int32),
        distance=jnp.array([0.5, 0.75], dtype=jnp.float64),
        active=jnp.array([True, False]),
    )

    assert jnp.array_equal(geom.stencil_axis, jnp.array([-1, -1], dtype=jnp.int32))
    assert jnp.array_equal(geom.stencil_side, jnp.zeros((2,), dtype=jnp.int32))
    assert jnp.array_equal(geom.stencil_distance, jnp.zeros((2,), dtype=jnp.float64))

    leaves, treedef = jax.tree_util.tree_flatten(geom)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jnp.array_equal(restored.stencil_axis, geom.stencil_axis)
    assert jnp.array_equal(restored.stencil_side, geom.stencil_side)
    assert jnp.array_equal(restored.stencil_distance, geom.stencil_distance)


def test_local_cut_wall_geometry_stencil_metadata_explicit_and_shape_checks() -> None:
    geom = _local_cut_wall_geometry(
        owner_i=jnp.array([0], dtype=jnp.int32),
        owner_j=jnp.array([0], dtype=jnp.int32),
        owner_k=jnp.array([0], dtype=jnp.int32),
        distance=jnp.array([0.5], dtype=jnp.float64),
        active=jnp.array([True]),
        stencil_axis=jnp.array([0], dtype=jnp.int32),
        stencil_side=jnp.array([1], dtype=jnp.int32),
        stencil_distance=jnp.array([0.25], dtype=jnp.float64),
    )

    assert int(geom.stencil_axis[0]) == 0
    assert int(geom.stencil_side[0]) == 1
    assert float(geom.stencil_distance[0]) == pytest.approx(0.25)

    with pytest.raises(ValueError, match="stencil_axis"):
        _local_cut_wall_geometry(
            owner_i=jnp.array([0], dtype=jnp.int32),
            owner_j=jnp.array([0], dtype=jnp.int32),
            owner_k=jnp.array([0], dtype=jnp.int32),
            distance=jnp.array([0.5], dtype=jnp.float64),
            active=jnp.array([True]),
            stencil_axis=jnp.array([0, 1], dtype=jnp.int32),
        )


def test_build_local_coordinate_stencil_dependencies_from_cut_wall_geometry() -> None:
    layout = HaloLayout3D((2, 2, 2), 1)
    geom = _local_cut_wall_geometry(
        owner_i=jnp.array([0, 1], dtype=jnp.int32),
        owner_j=jnp.array([1, 0], dtype=jnp.int32),
        owner_k=jnp.array([1, 0], dtype=jnp.int32),
        distance=jnp.array([0.5, 0.75], dtype=jnp.float64),
        active=jnp.array([True, True]),
        stencil_axis=jnp.array([0, -1], dtype=jnp.int32),
        stencil_side=jnp.array([1, 0], dtype=jnp.int32),
        stencil_distance=jnp.array([0.25, 0.0], dtype=jnp.float64),
    )

    dependencies = build_local_coordinate_stencil_dependency_map_from_cut_wall_geometry(
        layout,
        geom,
    )

    assert dependencies.remote is None
    assert jnp.array_equal(
        dependencies.local.target_flat,
        jnp.array([3, 4], dtype=jnp.int32),
    )
    assert jnp.array_equal(dependencies.local.value_slot, jnp.array([0, 1]))
    assert jnp.array_equal(dependencies.local.axis, jnp.array([0, -1]))
    assert jnp.array_equal(dependencies.local.side, jnp.array([1, 0]))
    assert jnp.allclose(dependencies.local.distance, jnp.array([0.25, 0.0]))
    assert jnp.array_equal(dependencies.local.active, jnp.array([True, False]))


def test_remote_fci_dependency_exchange_populates_cut_wall_values_from_bc() -> None:
    domain = _domain(
        owned_shape=(2, 2, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    field_halo = jnp.zeros(layout.cell_halo_shape, dtype=jnp.float64)
    field_halo = field_halo.at[1, 1, 1].set(5.0)
    field_halo = field_halo.at[2, 1, 2].set(11.0)
    cut_wall_geometry = _local_cut_wall_geometry(
        owner_i=jnp.array([0, 1], dtype=jnp.int32),
        owner_j=jnp.array([0, 0], dtype=jnp.int32),
        owner_k=jnp.array([0, 1], dtype=jnp.int32),
        distance=jnp.array([0.5, 2.0], dtype=jnp.float64),
        active=jnp.array([True, True]),
    )
    cut_wall_bc = LocalCutWallBC3D(
        kind=jnp.array([BC_DIRICHLET, BC_NEUMANN], dtype=jnp.int32),
        value=jnp.array([7.0, 3.0], dtype=jnp.float64),
        active=jnp.array([True, True]),
        max_wall_faces=2,
    )
    value_reconstructor = _local_cut_wall_value_reconstructor(
        cut_wall_geometry,
        neighbor_i=jnp.array([1, 2], dtype=jnp.int32),
        neighbor_j=jnp.array([1, 1], dtype=jnp.int32),
        neighbor_k=jnp.array([1, 2], dtype=jnp.int32),
        active=jnp.array([True, True]),
    )

    local = LocalFciLocalDependencyTable(
        target_flat=jnp.zeros((1,), dtype=jnp.int32),
        source_i=jnp.zeros((1,), dtype=jnp.int32),
        source_j=jnp.zeros((1,), dtype=jnp.int32),
        source_k=jnp.zeros((1,), dtype=jnp.int32),
        weight=jnp.zeros((1,), dtype=jnp.float64),
        active=jnp.zeros((1,), dtype=bool),
    )
    remote = LocalFciRemoteDependencyTable(
        target_flat=jnp.arange(3, dtype=jnp.int32),
        weight=jnp.ones((3,), dtype=jnp.float64),
        receive_slot=jnp.arange(3, dtype=jnp.int32),
        active=jnp.ones((3,), dtype=bool),
        request_active=jnp.array([True, True, False]),
        request_dependency_kind=jnp.full((3,), FCI_DEP_CUT_WALL, dtype=jnp.int32),
        request_source_global_i=jnp.zeros((3,), dtype=jnp.int32),
        request_source_global_j=jnp.zeros((3,), dtype=jnp.int32),
        request_source_global_k=jnp.zeros((3,), dtype=jnp.int32),
        request_source_shard_index=jnp.zeros((3, 3), dtype=jnp.int32),
        request_source_shard_linear=jnp.zeros((3,), dtype=jnp.int32),
        request_source_owner_local_i=jnp.zeros((3,), dtype=jnp.int32),
        request_source_owner_local_j=jnp.zeros((3,), dtype=jnp.int32),
        request_source_owner_local_k=jnp.zeros((3,), dtype=jnp.int32),
        request_value_slot=jnp.array([0, 1, 0], dtype=jnp.int32),
    )
    direction = LocalFciDirectionMap(
        layout=layout,
        local=local,
        remote=remote,
        connection_length=jnp.ones(layout.owned_shape, dtype=jnp.float64),
    )

    values = RemoteFciDependencyExchange()(
        field_halo=field_halo,
        direction=direction,
        context=StencilBuilderContext(
            layout=layout,
            domain=domain,
            cut_wall_geometry=cut_wall_geometry,
            cut_wall_value_reconstructor=value_reconstructor,
        ),
        cut_wall_bc=cut_wall_bc,
    )

    assert jnp.allclose(values, jnp.array([7.0, 11.0, 0.0]))


def test_remote_fci_dependency_exchange_single_shard_values() -> None:
    domain = _domain(
        owned_shape=(2, 2, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    n_halo_cells = (
        layout.cell_halo_shape[0]
        * layout.cell_halo_shape[1]
        * layout.cell_halo_shape[2]
    )
    field_halo = jnp.arange(
        n_halo_cells,
        dtype=jnp.float64,
    ).reshape(layout.cell_halo_shape)

    local = LocalFciLocalDependencyTable(
        target_flat=jnp.zeros((1,), dtype=jnp.int32),
        source_i=jnp.zeros((1,), dtype=jnp.int32),
        source_j=jnp.zeros((1,), dtype=jnp.int32),
        source_k=jnp.zeros((1,), dtype=jnp.int32),
        weight=jnp.zeros((1,), dtype=jnp.float64),
        active=jnp.zeros((1,), dtype=bool),
    )
    remote = LocalFciRemoteDependencyTable(
        target_flat=jnp.arange(3, dtype=jnp.int32),
        weight=jnp.ones((3,), dtype=jnp.float64),
        receive_slot=jnp.arange(3, dtype=jnp.int32),
        active=jnp.ones((3,), dtype=bool),
        request_active=jnp.ones((3,), dtype=bool),
        request_dependency_kind=jnp.array(
            [
                FCI_DEP_FIELD_INTERIOR,
                FCI_DEP_PHYSICAL_BOUNDARY,
                FCI_DEP_CUT_WALL,
            ],
            dtype=jnp.int32,
        ),
        request_source_global_i=jnp.zeros((3,), dtype=jnp.int32),
        request_source_global_j=jnp.zeros((3,), dtype=jnp.int32),
        request_source_global_k=jnp.zeros((3,), dtype=jnp.int32),
        request_source_shard_index=jnp.zeros((3, 3), dtype=jnp.int32),
        request_source_shard_linear=jnp.zeros((3,), dtype=jnp.int32),
        request_source_owner_local_i=jnp.array([1, 0, 0], dtype=jnp.int32),
        request_source_owner_local_j=jnp.array([1, 1, 0], dtype=jnp.int32),
        request_source_owner_local_k=jnp.array([1, 1, 0], dtype=jnp.int32),
        request_value_slot=jnp.array([0, 0, 0], dtype=jnp.int32),
    )
    direction = LocalFciDirectionMap(
        layout=layout,
        local=local,
        remote=remote,
        connection_length=jnp.ones(layout.owned_shape, dtype=jnp.float64),
    )
    cut_wall_geometry = _local_cut_wall_geometry(
        owner_i=jnp.array([0], dtype=jnp.int32),
        owner_j=jnp.array([0], dtype=jnp.int32),
        owner_k=jnp.array([0], dtype=jnp.int32),
        distance=jnp.array([0.5], dtype=jnp.float64),
        active=jnp.array([True]),
    )
    cut_wall_bc = LocalCutWallBC3D(
        kind=jnp.array([BC_DIRICHLET], dtype=jnp.int32),
        value=jnp.array([42.0], dtype=jnp.float64),
        active=jnp.array([True]),
        max_wall_faces=1,
    )
    value_reconstructor = _local_cut_wall_value_reconstructor(
        cut_wall_geometry,
        neighbor_i=jnp.array([1], dtype=jnp.int32),
        neighbor_j=jnp.array([1], dtype=jnp.int32),
        neighbor_k=jnp.array([1], dtype=jnp.int32),
        active=jnp.array([True]),
    )

    remote_values = RemoteFciDependencyExchange()(
        field_halo=field_halo,
        direction=direction,
        context=StencilBuilderContext(
            layout=layout,
            domain=domain,
            cut_wall_geometry=cut_wall_geometry,
            cut_wall_value_reconstructor=value_reconstructor,
        ),
        cut_wall_bc=cut_wall_bc,
    )

    assert jnp.allclose(
        remote_values,
        jnp.array([field_halo[1, 1, 1], field_halo[0, 1, 1], 42.0]),
    )


def test_remote_local_stencil_dependency_exchange_single_shard_cut_wall_value() -> None:
    domain = _domain(
        owned_shape=(2, 2, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    field_halo = jnp.zeros(layout.cell_halo_shape, dtype=jnp.float64)
    field_halo = field_halo.at[1, 1, 1].set(5.0)
    cut_wall_geometry = _local_cut_wall_geometry(
        owner_i=jnp.array([0], dtype=jnp.int32),
        owner_j=jnp.array([0], dtype=jnp.int32),
        owner_k=jnp.array([0], dtype=jnp.int32),
        distance=jnp.array([0.5], dtype=jnp.float64),
        active=jnp.array([True]),
        stencil_axis=jnp.array([0], dtype=jnp.int32),
        stencil_side=jnp.array([1], dtype=jnp.int32),
        stencil_distance=jnp.array([0.25], dtype=jnp.float64),
    )
    cut_wall_bc = LocalCutWallBC3D(
        kind=jnp.array([BC_DIRICHLET], dtype=jnp.int32),
        value=jnp.array([42.0], dtype=jnp.float64),
        active=jnp.array([True]),
        max_wall_faces=1,
    )
    value_reconstructor = _local_cut_wall_value_reconstructor(
        cut_wall_geometry,
        neighbor_i=jnp.array([1], dtype=jnp.int32),
        neighbor_j=jnp.array([1], dtype=jnp.int32),
        neighbor_k=jnp.array([1], dtype=jnp.int32),
        active=jnp.array([True]),
    )
    remote = LocalCoordinateStencilRemoteDependencyTable(
        target_flat=jnp.array([0], dtype=jnp.int32),
        axis=jnp.array([0], dtype=jnp.int32),
        side=jnp.array([1], dtype=jnp.int32),
        receive_slot=jnp.array([0], dtype=jnp.int32),
        distance=jnp.array([0.25], dtype=jnp.float64),
        active=jnp.array([True]),
        request_active=jnp.array([True]),
        request_dependency_kind=jnp.array([FCI_DEP_CUT_WALL], dtype=jnp.int32),
        request_source_global_i=jnp.zeros((1,), dtype=jnp.int32),
        request_source_global_j=jnp.zeros((1,), dtype=jnp.int32),
        request_source_global_k=jnp.zeros((1,), dtype=jnp.int32),
        request_source_shard_index=jnp.zeros((1, 3), dtype=jnp.int32),
        request_source_shard_linear=jnp.zeros((1,), dtype=jnp.int32),
        request_source_owner_local_i=jnp.zeros((1,), dtype=jnp.int32),
        request_source_owner_local_j=jnp.zeros((1,), dtype=jnp.int32),
        request_source_owner_local_k=jnp.zeros((1,), dtype=jnp.int32),
        request_value_slot=jnp.zeros((1,), dtype=jnp.int32),
    )
    dependencies = LocalCoordinateStencilDependencyMap3D(
        layout=layout,
        local=LocalCoordinateStencilLocalDependencyTable.empty(),
        remote=remote,
    )

    values = RemoteLocalStencilDependencyExchange()(
        field_halo=field_halo,
        dependencies=dependencies,
        context=StencilBuilderContext(
            layout=layout,
            domain=domain,
            cut_wall_geometry=cut_wall_geometry,
            cut_wall_value_reconstructor=value_reconstructor,
        ),
        cut_wall_bc=cut_wall_bc,
    )

    assert jnp.allclose(values, jnp.array([42.0]))


@pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="requires two local devices for a collective reverse-exchange test",
)
def test_two_shard_reverse_halo_accumulator_routes_nonperiodic_faces_and_components() -> None:
    """Remote aggregate residuals cross one face and preserve component axes."""
    owned_shape = (3, 2, 2)
    domain = _domain(
        owned_shape=owned_shape,
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        mesh_axis_names=("x", None, None),
    )
    layout = domain.layout
    h = layout.halo_width

    def make_upper_payload(shard: int) -> jax.Array:
        field = jnp.zeros(layout.cell_halo_shape + (2,), dtype=jnp.float64)
        if shard == 0:
            # A source on shard 0 merged into a lower-face owner on shard 1.
            field = field.at[h + owned_shape[0], h, h].set(jnp.array([-3.0, 5.0]))
            # Unrelated owned data must survive the accumulator unchanged.
            field = field.at[h + 1, h, h].set(jnp.array([11.0, 13.0]))
        return field

    fields = stack_on_devices(
        [make_upper_payload(0), make_upper_payload(1)], jax.local_devices()[:2]
    )
    accumulated = jax.pmap(
        lambda field: accumulate_halo_contributions_to_owned(
            field, domain, exchange_axes=(True, False, False)
        ),
        axis_name="x",
    )(fields)

    expected = jnp.zeros((2,) + owned_shape + (2,), dtype=jnp.float64)
    expected = expected.at[0, 1, 0, 0].set(jnp.array([11.0, 13.0]))
    expected = expected.at[1, 0, 0, 0].set(jnp.array([-3.0, 5.0]))
    assert jnp.array_equal(accumulated, expected)

    # Reverse direction: a shard-1 lower halo reaches shard-0's upper owner.
    reverse = jnp.zeros_like(fields)
    reverse = reverse.at[1, 0, h, h].set(jnp.array([7.0, -2.0]))
    reverse_accumulated = jax.pmap(
        lambda field: accumulate_halo_contributions_to_owned(
            field, domain, exchange_axes=(True, False, False)
        ),
        axis_name="x",
    )(reverse)
    reverse_expected = jnp.zeros_like(accumulated)
    reverse_expected = reverse_expected.at[0, -1, 0, 0].set(jnp.array([7.0, -2.0]))
    assert jnp.array_equal(reverse_accumulated, reverse_expected)


@pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="requires two local devices for a compact-face routing test",
)
def test_two_shard_compact_face_contribution_is_unique_and_conservative() -> None:
    """One face evaluator yields exactly one +F/-F owner pair after routing."""
    owned_shape = (3, 2, 2)
    domain = _domain(
        owned_shape=owned_shape,
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        mesh_axis_names=("x", None, None),
    )
    layout = domain.layout
    h = layout.halo_width

    def evaluator_rows(shard: int) -> jax.Array:
        field = jnp.zeros(layout.cell_halo_shape, dtype=jnp.float64)
        if shard == 0:
            # The evaluator owns +F locally and routes the sole -F to the
            # adjacent aggregate.  A poisoned unrelated owned slot confirms
            # that the routing layer does not duplicate or overwrite storage.
            field = field.at[h + 1, h, h].set(4.0)
            field = field.at[h + owned_shape[0], h, h].set(-4.0)
            field = field.at[h + 2, h + 1, h + 1].set(17.0)
        return field

    payload = stack_on_devices(
        [evaluator_rows(0), evaluator_rows(1)], jax.local_devices()[:2]
    )
    owners = jax.pmap(
        lambda field: accumulate_halo_contributions_to_owned(
            field, domain, exchange_axes=(True, False, False)
        ),
        axis_name="x",
    )(payload)
    assert owners[0, 1, 0, 0] == 4.0
    assert owners[1, 0, 0, 0] == -4.0
    assert owners[0, 2, 1, 1] == 17.0
    assert jnp.sum(owners) == 17.0
    # Removing the unrelated poisoned value reveals the compact face pair is
    # exactly conservative, with no second evaluator contribution.
    face_only_sum = jnp.sum(owners) - owners[0, 2, 1, 1]
    assert face_only_sum == 0.0
