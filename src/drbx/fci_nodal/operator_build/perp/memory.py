"""Build SBP metric slabs and periodic face coefficients on the build owner."""
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec

import numpy as np

from ...operators.nodal.nodal_layout import node_points, wall_points
from ...operators.nodal.nodal_plan import NodalMetric
from ...operators.nodal.sbp_laplacian_plan import LaplacianMetric
from ...operators.perp.sbp_laplacian_apply import PLAN_HALO
from ...operators.perp.sbp_owner import OwnerSBPSlice, SlabLayout
from .extraction import _laplacian_values, _nodal_values, production_laplacian_values


def _sample_slab(options, layout, begin, end, provider, *, include_mms):
    if not 0 <= begin < end <= layout.n_eta or options.chunk < 1:
        raise ValueError("Invalid perpendicular slab or sampling chunk")
    planes = slice(begin, end)
    points = node_points(layout, planes=planes)
    wp = wall_points(layout, layout.walls[0], planes=planes)
    nodal = _nodal_values(provider, points, options.chunk)
    sample = _laplacian_values if include_mms else production_laplacian_values
    lap = sample(provider.reference, points, wp, options.chunk)
    fields = dict(h=nodal.h, jac=nodal.jac, B=nodal.B, K=nodal.K, A=lap["A"],
                  ginv_u=lap["ginv_u"], wall_J=lap["wall_J"], wall_ginv_u=lap["wall_ginv_u"])
    if include_mms:
        fields.update(points=points, wall_points=wp, divA=lap["divA"], wall_A_row=lap["wall_A"][..., 0, :])
    if not all(np.isfinite(x).all() for x in fields.values()) or np.any(nodal.jac <= 0) or np.any(nodal.B <= 0):
        raise ValueError("Nonfinite perpendicular geometry or nonpositive nodal Jacobian or field")
    if np.max(np.abs(nodal.jac - lap["J"])) > 1e-12 * np.max(np.abs(nodal.jac)):
        raise ValueError("Perpendicular metric evaluations disagree on the nodal Jacobian")
    return fields, float(lap["sign"])


def sample_perpendicular_slab(options, layout, begin, end, provider, *, include_mms=True):
    """Evaluate one contiguous slab. MMS additionally uses tensor derivatives at its nodes."""
    fields, _ = _sample_slab(options, layout, begin, end, provider, include_mms=include_mms)
    return fields


class PerpendicularGeometry:
    """Owned slabs and circular neighbour windows over the in-memory metric."""

    def __init__(self, layout, edges, slabs, setup, options):
        self.layout = layout
        self.edges = edges
        self.parts = len(slabs)
        self._slabs = slabs
        self.tau, self.tau_w, self.rings_per_block = setup
        self.manifest = dict(N=layout.n, n_eta=layout.n_eta, P=layout.P, owner_count=self.parts,
                             edges=edges, symmetry=options.symmetry, field_periods=options.field_periods)

    def read(self, owner, *, leaves=None, halo=0):
        if type(owner) is not int or not 0 <= owner < self.parts or type(halo) is not int or not 0 <= halo <= 4:
            raise ValueError("Invalid perpendicular owner or halo width")
        begin, end = self.edges[owner:owner + 2]
        slabs = self._slabs
        values = {}
        for name in slabs[owner] if leaves is None else leaves:
            if name in ('points', 'wall_points'):
                planes = np.arange(begin - halo, end + halo) % self.layout.n_eta
                if name == 'points':
                    values[name] = node_points(self.layout, planes=planes)
                else:
                    values[name] = wall_points(self.layout, self.layout.walls[0], planes=planes)
                continue
            local_array = slabs[owner][name]
            if halo:
                left = slabs[(owner - 1) % self.parts][name][-halo:]
                right = slabs[(owner + 1) % self.parts][name][:halo]
                xp = jnp if isinstance(local_array, jax.Array) else np
                local_array = xp.concatenate((left, local_array, right))
            values[name] = local_array
        return values

    def read_window(self, name, begin, end):
        """Collect only the requested periodic plane span from its source shards."""
        from ...build_mesh import current_mesh

        planes = np.arange(begin, end, dtype=int) % self.layout.n_eta
        if not len(planes):
            raise ValueError("Perpendicular windows require a positive number of planes")
        sample = self._slabs[0][name]

        def spans(ids):
            owners = np.searchsorted(self.edges, ids, side="right") - 1
            breaks = np.flatnonzero((np.diff(owners) != 0) | (np.diff(ids) != 1)) + 1
            for group in np.split(np.arange(len(ids)), breaks):
                first, last = int(group[0]), int(group[-1])
                owner = owners[first]
                yield self._slabs[owner][name], ids[first]-self.edges[owner], ids[last]-self.edges[owner]+1

        if not isinstance(sample, jax.Array):
            return np.concatenate([x[lo:hi] for x, lo, hi in spans(planes)])

        def placed(array, lo, hi, device):
            # Slicing across a partitioned eta axis can otherwise collect the
            # full tensor. Intersect the request with its addressable rectangles.
            result = None
            shape = (int(hi-lo), *array.shape[1:])
            for shard in array.addressable_shards:
                if shard.replica_id:
                    continue
                bounds = [axis.indices(n) for axis, n in zip(shard.index, array.shape, strict=True)]
                start, stop, _ = bounds[0]
                a, b = max(start, lo), min(stop, hi)
                if a >= b:
                    continue
                piece = jax.device_put(shard.data[a-start:b-start], device)
                if piece.shape == shape:
                    return piece
                if result is None:
                    result = jnp.empty(shape, dtype=array.dtype, device=device)
                target = (slice(a-lo, b-lo), *(slice(u, v) for u, v, _ in bounds[1:]))
                result = result.at[target].set(piece)
            return result

        mesh = current_mesh()
        devices = (jax.local_devices()[0],) if mesh is None else tuple(mesh.devices.flat)
        # Keep divisible windows plane-sharded. An uneven short window is
        # collected once before the coefficient kernel redistributes its nodes.
        if len(planes) % len(devices):
            devices = devices[:1]
        blocks = []
        for ids, device in zip(np.split(planes, len(devices)), devices, strict=True):
            pieces = [placed(x, lo, hi, device) for x, lo, hi in spans(ids)]
            blocks.append(pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces))
        if len(blocks) == 1:
            return blocks[0]
        partition = jax.sharding.NamedSharding(mesh, PartitionSpec(mesh.axis_names[0]))
        return jax.make_array_from_single_device_arrays((len(planes), *sample.shape[1:]), partition, blocks)

    def read_owner_sbp(self, owner, *, edges):
        if tuple(edges) != self.edges:
            raise ValueError("SBP slab edges differ from the perpendicular geometry")
        fields = self.read(owner, leaves=("h", "jac", "B", "K", "ge_diag"))
        halo = self.read(owner, leaves=("A", "jac", "ginv_u", "aee_h"), halo=PLAN_HALO)
        return OwnerSBPSlice(NodalMetric(fields["h"], fields["jac"], fields["B"], fields["K"]),
                             LaplacianMetric(halo["A"], halo["jac"], halo["ginv_u"]),
                             halo["aee_h"], self.tau, self.tau_w, fields["ge_diag"], self.rings_per_block)


def build_perpendicular(options, layout, edges, provider, *, memory_budget_bytes=None):
    """Sample and retain the production slabs, then reduce the global SBP coefficients."""
    edges = tuple(edges)
    partition = SlabLayout(layout.n_eta, len(edges) - 1)
    if edges != partition.edges or (options.n_eta, options.resolution) != (layout.n_eta, layout.n):
        raise ValueError("Perpendicular options or slab boundaries differ from the nodal layout")
    if options.layout_kind != "zernike_core_ring" or options.symmetry not in ("none", "nfp"):
        raise ValueError("Unsupported perpendicular geometry layout or symmetry")
    from contextlib import nullcontext
    from ...build_mesh import build_mesh, current_mesh
    from .sharded import sample_geometry

    mesh = current_mesh()
    with (build_mesh(1) if mesh is None else nullcontext(mesh)) as active:
        fields, setup = sample_geometry(options, layout, provider, active, memory_budget_bytes)
    slabs = [{key: value[a:b] for key, value in fields.items()} for a, b in zip(edges[:-1], edges[1:])]
    return PerpendicularGeometry(layout, edges, slabs, setup, options)
