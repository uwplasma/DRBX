"""Halo checks collected from both backend test modules.

Each module supplies its own implementation through the halo_backend fixture.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import ModuleType

import jax
import jax.numpy as jnp
import pytest

from tests.sharded_inputs import stack_on_devices

# Let pytest rewrite assertions here while collecting cases in the backend modules.
__test__ = False


@dataclass(frozen=True)
class HaloBackend:
    geometry: ModuleType
    boundaries: ModuleType
    halo: ModuleType
    helpers: ModuleType


def make_domain(
    geometry: ModuleType,
    *,
    owned_shape: tuple[int, int, int],
    shard_counts: tuple[int, int, int],
    periodic_axes: tuple[bool, bool, bool],
    halo_width: int = 1,
    mesh_axis_names: tuple[str | None, str | None, str | None] = (None, None, None),
):
    layout = geometry.HaloLayout3D(owned_shape, halo_width)
    spec = geometry.ShardSpec3D(
        global_shape=tuple(
            size * count for size, count in zip(owned_shape, shard_counts)
        ),
        owned_start=(0, 0, 0),
        owned_stop=owned_shape,
        shard_index=(0, 0, 0),
        shard_counts=shard_counts,
        periodic_axes=periodic_axes,
        halo_width=halo_width,
    )
    return geometry.LocalDomain3D(
        layout=layout,
        shard_spec=spec,
        mesh_axis_names=mesh_axis_names,
    )


def test_halo_exchange_static_config_roundtrips_through_pytree(
    halo_backend: HaloBackend,
) -> None:
    exchange = halo_backend.halo.HaloExchange3D(
        exchange_axes=(True, False, False),
    )

    leaves, treedef = jax.tree_util.tree_flatten(exchange)
    assert leaves == []
    restored = jax.tree_util.tree_unflatten(treedef, [])
    assert restored == exchange


def test_single_shard_exchange_preserves_input(halo_backend: HaloBackend) -> None:
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=(2, 3, 4),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, True, True),
    )
    field = jnp.arange(jnp.prod(jnp.asarray(domain.layout.cell_halo_shape))).reshape(
        domain.layout.cell_halo_shape
    )
    exchange = halo_backend.halo.HaloExchange3D(
        exchange_axes=(True, True, True),
    )

    assert jnp.array_equal(exchange(field, domain), field)


def test_shard_side_kinds_default_and_describe_global_boundaries(
    halo_backend: HaloBackend,
) -> None:
    geometry = halo_backend.geometry
    periodic = geometry.ShardSpec3D(
        global_shape=(8, 4, 4),
        owned_start=(0, 0, 0),
        owned_stop=(4, 4, 4),
        shard_index=(0, 0, 0),
        shard_counts=(2, 1, 1),
        periodic_axes=(True, False, False),
    )
    assert periodic.lower_side_kind(0) == geometry.SIDE_SIMPLE_PERIODIC
    assert periodic.upper_side_kind(0) == geometry.SIDE_SIMPLE_PERIODIC
    assert periodic.allows_regular_exchange_lower(0)
    assert periodic.allows_regular_exchange_upper(0)

    topology = geometry.ShardSpec3D(
        global_shape=(8, 4, 4),
        owned_start=(0, 0, 0),
        owned_stop=(4, 4, 4),
        shard_index=(0, 0, 0),
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        side_kind_lower=(
            geometry.SIDE_AXIS_REGULAR,
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
        ),
        side_kind_upper=(
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
        ),
    )
    assert topology.has_topology_lower(0)
    assert not topology.allows_regular_exchange_lower(0)
    assert topology.has_physical_upper(0) is False

    interior = geometry.ShardSpec3D(
        global_shape=(8, 4, 4),
        owned_start=(4, 0, 0),
        owned_stop=(8, 4, 4),
        shard_index=(1, 0, 0),
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        side_kind_lower=(
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
        ),
        side_kind_upper=(
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
        ),
    )
    assert interior.allows_regular_exchange_lower(0)
    assert interior.has_physical_lower(0) is False


def test_physical_ghost_filler_uses_axis_specific_dynamic_bc(
    halo_backend: HaloBackend,
) -> None:
    halo = halo_backend.halo
    boundaries = halo_backend.boundaries
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=(2, 3, 4),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    layout = domain.layout
    field = jnp.full(layout.cell_halo_shape, -9.0)
    field = field.at[layout.owned_slices_cell].set(1.0)

    bc = boundaries.LocalBoundaryFaceBC3D.empty(layout)
    bc = replace(
        bc,
        kind_x=bc.kind_x.at[0].set(boundaries.BC_DIRICHLET).at[-1].set(boundaries.BC_NEUMANN),
        value_x=bc.value_x.at[0].set(4.0).at[-1].set(2.0),
        mask_x=bc.mask_x.at[0].set(True).at[-1].set(True),
    )

    def weights(owned_coefficient: float, bc_coefficient: float) -> halo.GhostFillWeights1D:
        return halo.GhostFillWeights1D(
            owned_weights=jnp.array([[owned_coefficient]]),
            bc_weights=jnp.array([bc_coefficient]),
        )

    filler = halo.PhysicalGhostCellFiller3D(
        dirichlet=(weights(1.0, 10.0), weights(2.0, 20.0), weights(3.0, 30.0)),
        neumann_lower=(weights(1.0, 5.0), weights(2.0, 6.0), weights(3.0, 7.0)),
        neumann_upper=(weights(1.0, 5.0), weights(2.0, 6.0), weights(3.0, 7.0)),
    )

    filled = filler(field, domain, bc)
    owned = layout.owned_slices_cell
    assert jnp.all(filled[0, owned[1], owned[2]] == 41.0)
    assert jnp.all(filled[-1, owned[1], owned[2]] == 11.0)

    # Only one-ghost-direction face slabs are supported. Halo edges/corners
    # remain untouched because current operators do not consume them.
    assert filled[0, 0, 0] == -9.0
    assert jnp.all(filled[owned[0], 0, owned[2]] == -9.0)
    assert jnp.all(filled[owned[0], owned[1], 0] == -9.0)


def test_local_periodic_topology_rule_fills_only_undecomposed_periodic_faces(
    halo_backend: HaloBackend,
) -> None:
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=(2, 4, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, True, False),
    )
    layout = domain.layout
    field = jnp.full(layout.cell_halo_shape, -99.0)
    owned = jnp.arange(jnp.prod(jnp.asarray(layout.owned_shape))).reshape(layout.owned_shape)
    field = field.at[layout.owned_slices_cell].set(owned)

    filled = halo_backend.halo.LocalPeriodicTopologyRule3D()(field, domain)
    h = layout.halo_width
    assert jnp.array_equal(filled[h : h + 2, 0, h : h + 2], owned[:, -1, :])
    assert jnp.array_equal(filled[h : h + 2, h + 4, h : h + 2], owned[:, 0, :])
    assert jnp.all(filled[0, :, :] == -99.0)


def test_radial_axis_regular_scalar_rule_rolls_theta_and_preserves_edges(
    halo_backend: HaloBackend,
) -> None:
    geometry = halo_backend.geometry
    base_domain = make_domain(
        geometry,
        owned_shape=(2, 4, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, True, False),
    )
    spec = replace(
        base_domain.shard_spec,
        side_kind_lower=(
            geometry.SIDE_AXIS_REGULAR,
            geometry.SIDE_SIMPLE_PERIODIC,
            geometry.SIDE_PHYSICAL,
        ),
        side_kind_upper=(
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_SIMPLE_PERIODIC,
            geometry.SIDE_PHYSICAL,
        ),
    )
    domain = replace(base_domain, shard_spec=spec)
    layout = domain.layout
    field = jnp.full(layout.cell_halo_shape, -99.0)
    owned = jnp.arange(jnp.prod(jnp.asarray(layout.owned_shape))).reshape(layout.owned_shape)
    field = field.at[layout.owned_slices_cell].set(owned)

    rule = halo_backend.halo.PolarAxisRegularScalarRule3D(angle_axis_name=None)
    filled = rule(field, domain)
    expected = jnp.roll(owned[0], shift=2, axis=0)
    assert jnp.array_equal(
        filled[0, layout.owned_slices_cell[1], layout.owned_slices_cell[2]], expected
    )
    assert filled[0, 0, 0] == -99.0


def test_topology_halo_filler_applies_rules_in_order_and_roundtrips(
    halo_backend: HaloBackend,
) -> None:
    halo = halo_backend.halo
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=(2, 4, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, True, False),
    )
    layout = domain.layout
    field = jnp.full(layout.cell_halo_shape, -99.0)
    field = field.at[layout.owned_slices_cell].set(1.0)
    filler = halo.TopologyHaloFiller3D(
        rules=(halo.LocalPeriodicTopologyRule3D(fill_axes=(False, True, False)),)
    )
    leaves, treedef = jax.tree_util.tree_flatten(filler)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert jnp.array_equal(restored(field, domain), filler(field, domain))


def test_local_domain_mesh_axis_names_roundtrip_and_runtime_helpers(
    halo_backend: HaloBackend,
) -> None:
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=(2, 2, 2),
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        mesh_axis_names=("x", None, None),
    )
    leaves, treedef = jax.tree_util.tree_flatten(domain)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)
    assert restored.mesh_axis_names == ("x", None, None)
    assert domain.runtime_shard_id(1) == 0


def test_local_physical_side_mask_respects_side_kind(halo_backend: HaloBackend) -> None:
    geometry = halo_backend.geometry
    base_domain = make_domain(
        geometry,
        owned_shape=(2, 2, 2),
        shard_counts=(1, 1, 1),
        periodic_axes=(False, False, False),
    )
    spec = replace(
        base_domain.shard_spec,
        side_kind_lower=(
            geometry.SIDE_AXIS_REGULAR,
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
        ),
        side_kind_upper=(
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_PHYSICAL,
        ),
    )
    domain = replace(base_domain, shard_spec=spec)
    helpers = halo_backend.helpers
    assert not bool(helpers.local_physical_side_active(domain, 0, "lower"))
    assert bool(helpers.local_physical_side_active(domain, 0, "upper"))
    assert not jnp.any(helpers._local_side_mask(domain, domain.layout, 0, "lower"))
    assert jnp.all(helpers._local_side_mask(domain, domain.layout, 0, "upper"))


@pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="requires two local devices for runtime shard helper test",
)
def test_local_domain_runtime_side_ownership_uses_spmd_index(
    halo_backend: HaloBackend,
) -> None:
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=(2, 2, 2),
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        mesh_axis_names=("x", None, None),
    )
    values = jax.pmap(
        lambda _: jnp.asarray(
            (
                domain.runtime_touches_lower(0),
                domain.runtime_touches_upper(0),
                domain.runtime_has_physical_lower(0),
                domain.runtime_has_physical_upper(0),
            )
        ),
        axis_name="x",
    )(jnp.zeros((2,)))
    assert jnp.array_equal(
        values,
        jnp.asarray(
            (
                (True, False, True, False),
                (False, True, False, True),
            )
        ),
    )


@pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="requires two local devices for distributed topology exchange",
)
def test_polar_axis_regular_rule_exchanges_theta_shards(
    halo_backend: HaloBackend,
) -> None:
    geometry = halo_backend.geometry
    domain = make_domain(
        geometry,
        owned_shape=(2, 2, 2),
        shard_counts=(1, 2, 1),
        periodic_axes=(False, True, False),
    )
    spec = replace(
        domain.shard_spec,
        side_kind_lower=(
            geometry.SIDE_AXIS_REGULAR,
            geometry.SIDE_SIMPLE_PERIODIC,
            geometry.SIDE_PHYSICAL,
        ),
        side_kind_upper=(
            geometry.SIDE_PHYSICAL,
            geometry.SIDE_SIMPLE_PERIODIC,
            geometry.SIDE_PHYSICAL,
        ),
    )
    domain = replace(domain, shard_spec=spec)
    layout = domain.layout
    rule = halo_backend.halo.PolarAxisRegularScalarRule3D(angle_axis_name="theta")

    def make_field(theta_shard: int) -> jax.Array:
        field = jnp.full(layout.cell_halo_shape, -99.0)
        global_theta = 2 * theta_shard + jnp.arange(2)
        i = jnp.arange(2)[:, None, None]
        j = global_theta[None, :, None]
        k = jnp.arange(2)[None, None, :]
        owned = 100.0 * i + 10.0 * j + k
        return field.at[layout.owned_slices_cell].set(owned)

    fields = stack_on_devices(
        [make_field(0), make_field(1)], jax.local_devices()[:2]
    )
    filled = jax.pmap(
        lambda field: rule(field, domain),
        axis_name="theta",
    )(fields)

    # A half-turn on four global angle cells maps shard 0 -> shard 1 and
    # shard 1 -> shard 0. The lower radial halo mirrors radial owned layer 0.
    assert jnp.array_equal(filled[0, 0, 1:3, 1:3], jnp.array([[20.0, 21.0], [30.0, 31.0]]))
    assert jnp.array_equal(filled[1, 0, 1:3, 1:3], jnp.array([[0.0, 1.0], [10.0, 11.0]]))


def make_cut_wall_value_reconstructor(
    reconstructor_type: type,
    cut_wall_geometry,
    *,
    neighbor_i: jnp.ndarray,
    neighbor_j: jnp.ndarray,
    neighbor_k: jnp.ndarray,
    active: jnp.ndarray,
):
    return reconstructor_type(
        cut_wall_geometry=cut_wall_geometry,
        neighbor_i=neighbor_i[:, None],
        neighbor_j=neighbor_j[:, None],
        neighbor_k=neighbor_k[:, None],
        weights=jnp.ones((neighbor_i.size, 1), dtype=jnp.float64),
        active=active,
        stencil_width=1,
        max_wall_faces=int(neighbor_i.size),
    )


def test_stencil_builder_context_accepts_local_cut_wall_objects(
    halo_backend: HaloBackend,
) -> None:
    boundaries = halo_backend.boundaries
    geometry = halo_backend.geometry
    layout = geometry.HaloLayout3D((2, 2, 2), 1)
    context = geometry.StencilBuilderContext(
        layout=layout,
        cut_wall_geometry=boundaries.LocalCutWallGeometry3D.empty(0),
        cut_wall_bc=boundaries.LocalCutWallBC3D.empty(0),
    )

    assert context.cut_wall_geometry.n_wall_faces == 0
    assert context.cut_wall_bc.n_wall_faces == 0


@pytest.mark.skipif(
    jax.local_device_count() < 2,
    reason="requires two local devices for a collective exchange test",
)
def test_two_shard_nonperiodic_exchange_fills_only_internal_faces(
    halo_backend: HaloBackend,
) -> None:
    owned_shape = (3, 2, 2)
    domain = make_domain(
        halo_backend.geometry,
        owned_shape=owned_shape,
        shard_counts=(2, 1, 1),
        periodic_axes=(False, False, False),
        mesh_axis_names=("x", None, None),
    )
    exchange = halo_backend.halo.HaloExchange3D(
        exchange_axes=(True, False, False),
    )
    layout = domain.layout

    def make_field(shard: int) -> jax.Array:
        field = jnp.full(layout.cell_halo_shape, -99.0)
        owned = (100.0 + 10.0 * shard) * jnp.ones(owned_shape)
        return field.at[layout.owned_slices_cell].set(owned)

    fields = stack_on_devices(
        [make_field(0), make_field(1)], jax.local_devices()[:2]
    )
    exchanged = jax.pmap(
        lambda field: exchange(field, domain),
        axis_name="x",
    )(fields)
    owned = layout.owned_slices_cell

    assert jnp.array_equal(
        exchanged[:, owned[0], owned[1], owned[2]],
        fields[:, owned[0], owned[1], owned[2]],
    )
    assert jnp.all(exchanged[0, 0, owned[1], owned[2]] == -99.0)
    assert jnp.all(exchanged[0, -1, owned[1], owned[2]] == 110.0)
    assert jnp.all(exchanged[1, 0, owned[1], owned[2]] == 100.0)
    assert jnp.all(exchanged[1, -1, owned[1], owned[2]] == -99.0)
    assert jnp.all(exchanged[:, owned[0], 0, :] == -99.0)
    assert jnp.all(exchanged[:, owned[0], owned[1], 0] == -99.0)
