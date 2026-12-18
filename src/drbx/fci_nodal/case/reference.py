"""Prepare the manufactured reference from the fitted field and published wall geometry."""

import numpy as np

from .budget import BuildBudget, available_budget
from .case import _flow
from .fields import checkpoint_fields
from .pipeline import field_identity, source_hashes
from ..operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout
from ..operator_build.perp.memory import sample_perpendicular_slab
from ..operators.parallel.case_sparse import path


def wall_geometry(case, owner):
    """Read only this owner's merged hits, in the order of its wall trace rows."""
    prefix = path(owner, "parallel/wall_hits/")
    points = case.read(prefix + "points")
    launches = case.read(prefix + "launch_nodes")
    count = case.metadata["hit_counts"][owner]
    if points.shape != (count, 3) or launches.shape != (count,):
        raise ValueError("Wall geometry differs from the owner's hit count")
    if points.dtype.kind != "f" or not np.isfinite(points).all():
        raise ValueError("Expected finite wall hit coordinates")
    lo, hi = case.metadata["owner_plane_offsets"][owner:owner+2]
    width = case.metadata["nodes_per_plane"]
    if launches.dtype.kind not in "iu" or np.any(launches < lo*width) or np.any(launches >= hi*width):
        raise ValueError("Expected integer wall launch nodes within the addressable owner")
    return points, launches


def mms_reference(options, directory, case):
    meta = case.metadata
    digests = source_hashes(options)
    if digests != meta["sources"]:
        raise ValueError("MMS device inputs differ from the built case")
    identity = field_identity(meta["scientific_settings"], digests)
    budget = BuildBudget(available_budget(options.memory_budget_bytes))
    fields = checkpoint_fields(options.metric, identity, directory / "tracing", budget,
                               expected_digest=meta["fitted_field_sha256"])
    if fields is None:
        raise FileNotFoundError("MMS requires the fitted evaluator from the case tracing checkpoint")
    layout = build_zernike_core_ring_layout(meta["resolution"], n_eta=meta["eta_planes"])

    def slab(begin, end):
        return sample_perpendicular_slab(options.perpendicular, layout, begin, end, fields.provider)

    return fields.evaluator, _flow(), layout, slab
