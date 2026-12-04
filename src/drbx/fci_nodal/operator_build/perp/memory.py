"""Build SBP metric slabs and periodic face coefficients on the build owner."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from threading import local

import numpy as np

from ...operators.nodal.nodal_layout import node_points, wall_points
from ...operators.nodal.nodal_plan import NodalMetric
from ...operators.nodal.sbp_laplacian_plan import LaplacianMetric
from ...operators.perp.sbp_laplacian_apply import PLAN_HALO
from ...operators.perp.sbp_owner import OwnerSBPSlice, SlabLayout
from .eta_filter import _filtered_metric_batch
from .extraction import _laplacian_values, _nodal_values, production_laplacian_values
from .sbp_setup import fill_sbp_setup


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
                local_array = np.concatenate((left, local_array, right))
            values[name] = local_array
        return values

    def read_owner_sbp(self, owner, *, edges):
        if tuple(edges) != self.edges:
            raise ValueError("SBP slab edges differ from the perpendicular geometry")
        fields = self.read(owner, leaves=("h", "jac", "B", "K", "ge_diag"))
        halo = self.read(owner, leaves=("A", "jac", "ginv_u", "aee_h"), halo=PLAN_HALO)
        return OwnerSBPSlice(NodalMetric(fields["h"], fields["jac"], fields["B"], fields["K"]),
                             LaplacianMetric(halo["A"], halo["jac"], halo["ginv_u"]),
                             halo["aee_h"], self.tau, self.tau_w, fields["ge_diag"], self.rings_per_block)


def _private_provider(provider):
    """Share the frozen evaluators but isolate each worker's mutable query caches."""
    worker = copy(provider)
    ref = copy(provider.reference)
    inner = copy(ref.wrapped)
    if hasattr(inner, "eta_filter_arm"):
        arm = copy(inner.eta_filter_arm)
        arm.column_field = copy(arm.column_field)
        arm.column_field._cache = {}
        inner.eta_filter_arm = arm
        inner._metric_batch = _filtered_metric_batch(inner, arm)
    ref._wrapped = inner
    worker._reference = ref
    return worker


def build_perpendicular(options, layout, edges, provider, *, memory_budget_bytes=None):
    """Sample and retain the production slabs, then reduce the global SBP coefficients."""
    edges = tuple(edges)
    partition = SlabLayout(layout.n_eta, len(edges) - 1)
    if edges != partition.edges or (options.n_eta, options.resolution) != (layout.n_eta, layout.n):
        raise ValueError("Perpendicular options or slab boundaries differ from the nodal layout")
    if options.layout_kind != "zernike_core_ring" or options.symmetry not in ("none", "nfp"):
        raise ValueError("Unsupported perpendicular geometry layout or symmetry")
    stored = layout.n_eta * (layout.P * 22 + layout.n * 4) * 8
    workers = min(options.workers, partition.parts)
    batch_planes = int(max(np.diff(edges)))
    if memory_budget_bytes is not None:
        plane_workspace = layout.P * 8 * 32
        room = memory_budget_bytes - stored
        if room < plane_workspace:
            raise MemoryError(f"Perpendicular metrics and one sampling plane require "
                              f"{stored + plane_workspace} bytes, available {memory_budget_bytes}")
        workers = max(1, min(workers, room // (batch_planes * plane_workspace)))
        batch_planes = min(batch_planes, room // (workers * plane_workspace))
    jobs = tuple(zip(edges[:-1], edges[1:]))

    def sample_owner(bounds, sampler):
        begin, end = bounds
        if end - begin <= batch_planes:
            return _sample_slab(options, layout, begin, end, sampler, include_mms=False)
        fields = {}
        sign = None
        for first in range(begin, end, batch_planes):
            last = min(first + batch_planes, end)
            rows, direction = _sample_slab(options, layout, first, last, sampler, include_mms=False)
            if sign is not None and direction != sign:
                raise ValueError("The Jacobian changes sign between perpendicular slabs")
            sign = direction
            for name, values in rows.items():
                if name not in fields:
                    fields[name] = np.empty((end - begin, *values.shape[1:]), dtype=values.dtype)
                fields[name][first - begin:last - begin] = values
            del rows, values
        return fields, sign

    if workers == 1:
        samples = [sample_owner(bounds, provider) for bounds in jobs]
    else:
        # Construct the common JAX functions before spawning threads. The reference
        # wrappers used during curvature sampling carry a per-thread query cache.
        provider.reference.autodiff()
        provider.reference.autodiff_perpendicular()
        state = local()
        def initialize():
            state.provider = _private_provider(provider)
        def sample(bounds):
            return sample_owner(bounds, state.provider)
        with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            samples = list(pool.map(sample, jobs))
    slabs, signs = zip(*samples, strict=True)
    if any(sign != signs[0] for sign in signs):
        raise ValueError("The Jacobian changes sign between perpendicular slabs")
    for slab in slabs:
        for name in ("aee_h", "ge_diag"):
            slab[name] = np.empty_like(slab["jac"])
    setup = fill_sbp_setup(layout, slabs, edges)
    return PerpendicularGeometry(layout, edges, slabs, setup, options)
