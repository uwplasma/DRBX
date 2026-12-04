"""Regenerate the selected MMS fixtures from the deck and committed traces."""
from dataclasses import replace
import numpy as np

from .budget import available_budget
from .case import _flow
from .fields import build_fields
from .pipeline import field_identity, settings, source_hashes
from .storage import CaseReader
from ..operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout
from ..operator_build.parallel.driver import build_polygon
from ..operator_build.perp.memory import sample_perpendicular_slab


class _ReferenceSlabs:
    def __init__(self, options, layout, edges, provider, owners):
        self.options, self.layout, self.provider = options, layout, provider
        self.edges = edges
        self.parts = len(edges) - 1
        self.owners = owners
        self.manifest = dict(N=layout.n, n_eta=layout.n_eta, P=layout.P)

    def read(self, owner, *, leaves):
        if owner not in self.owners:
            raise ValueError("MMS requested a nonlocal owner")
        begin, end = self.edges[owner:owner + 2]
        slab = sample_perpendicular_slab(self.options, self.layout, begin, end, self.provider)
        return {name:slab[name] for name in leaves}


def mms_reference(options, directory, owner_ids):
    with CaseReader(directory/"case.nc") as case:
        meta = case.metadata
    science, digests = settings(options), source_hashes(options)
    if science != meta["scientific_settings"] or digests != meta["sources"]:
        raise ValueError("MMS reference geometry or device inputs differ from the built case")
    identity = field_identity(science, digests)
    fields = build_fields(options.metric, identity)
    layout = build_zernike_core_ring_layout(meta["resolution"], n_eta=meta["eta_planes"])
    edges = tuple(meta["owner_plane_offsets"])
    reference = _ReferenceSlabs(options.perpendicular, layout, edges, fields.provider, tuple(owner_ids))
    # Each MMS rank replays committed calls locally. Worker count is operational.
    _, wall = build_polygon(replace(options.polygon, workers=1), checkpoint_dir=directory/"tracing", metric_evaluator=fields.metric,
                field_table=fields.table, input_identity=identity, replay_only=True,
                memory_budget_bytes=available_budget(options.memory_budget_bytes), log=lambda *_: None)
    launches = wall[:, 0].astype(np.int64) // layout.P
    owner_hits = {}
    for owner in reference.owners:
        begin, end = edges[owner:owner + 2]
        ids = np.flatnonzero((launches >= begin) & (launches < end))
        owner_hits[owner] = ids, wall[ids]
    return fields.evaluator, _flow(), reference, owner_hits.__getitem__
