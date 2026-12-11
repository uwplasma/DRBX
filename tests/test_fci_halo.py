from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import pytest

from drbx import geometry as halo_geometry
from drbx.native import fci_boundaries, fci_halo, fci_helpers
from drbx.geometry import (
    FCI_DEP_CUT_WALL,
    FCI_DEP_FIELD_INTERIOR,
    FCI_DEP_PHYSICAL_BOUNDARY,
    HaloLayout3D,
    LocalFciDirectionMap,
    LocalFciLocalDependencyTable,
    LocalFciRemoteDependencyTable,
    StencilBuilderContext,
)
from drbx.native.fci_boundaries import BC_DIRICHLET, BC_NEUMANN
from drbx.native.fci_boundaries import (
    LocalBoundaryConditionBuilder,
    LocalBoundaryData3D,
    LocalBoundaryFaceBC3D,
    LocalCutWallBC3D,
    LocalCutWallGeometry3D,
)
from drbx.native.fci_halo import (
    GhostFillWeights1D,
    LocalFciCutWallValueEvaluator,
    LocalStateAndBoundaryPreparer3D,
    PhysicalGhostCellFiller3D,
    PreparedLocalState3D,
    RemoteFciDependencyExchange,
)
from drbx.native.fci_2_field_rhs import Fci2FieldState
from drbx.native.fci_model import FciFieldBundle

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


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class _TwoFieldFaceBCBundle(FciFieldBundle):
    density: LocalBoundaryFaceBC3D
    v_parallel: LocalBoundaryFaceBC3D
    density_background: LocalBoundaryFaceBC3D


def test_local_state_and_boundary_preparer_wires_field_bundles() -> None:
    domain = _domain(
        owned_shape=(2, 3, 4),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    state_owned = Fci2FieldState(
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
        lambda state, geometry, domain, cut_wall_geometry: LocalBoundaryData3D(
            face_bc=face_bc
        )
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


def _local_cut_wall_geometry(
    *,
    owner_i: jnp.ndarray,
    owner_j: jnp.ndarray,
    owner_k: jnp.ndarray,
    distance: jnp.ndarray,
    active: jnp.ndarray,
) -> LocalCutWallGeometry3D:
    max_wall_faces = int(owner_i.size)
    zeros3 = (max_wall_faces, 3)
    zeros33 = (max_wall_faces, 3, 3)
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
    )


def test_local_fci_cut_wall_value_evaluator_uses_slot_values() -> None:
    layout = HaloLayout3D((2, 2, 2), 1)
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

    values = LocalFciCutWallValueEvaluator()(
        field_halo=field_halo,
        cut_wall_geometry=cut_wall_geometry,
        cut_wall_bc=cut_wall_bc,
        context=StencilBuilderContext(
            layout=layout,
            cut_wall_value_reconstructor=value_reconstructor,
        ),
        value_slot=jnp.array([0, 1, 0], dtype=jnp.int32),
        active=jnp.array([True, True, False]),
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
            cut_wall_bc=cut_wall_bc,
            cut_wall_value_reconstructor=value_reconstructor,
        ),
    )

    assert jnp.allclose(
        remote_values,
        jnp.array([field_halo[1, 1, 1], field_halo[0, 1, 1], 42.0]),
    )
