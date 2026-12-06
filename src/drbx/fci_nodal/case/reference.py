"""Regenerate the selected MMS fixtures from the deck and committed traces."""
import numpy as np

from .budget import BuildBudget, available_budget
from .case import _flow
from .fields import checkpoint_fields
from .pipeline import field_identity, settings, source_hashes
from .storage import CaseReader
from ..operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout
from ..operator_build.parallel.driver import build_polygon
from ..operator_build.perp.memory import sample_perpendicular_slab
from ..operators.parallel.case_sparse import path, read_ids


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
    owner_ids = tuple(owner_ids)
    hits = None
    with CaseReader(directory/"case.nc") as case:
        meta = case.metadata
        coordinates = {owner: path(owner, "parallel/wall_hits/mms_coordinates") for owner in owner_ids}
        if all(key in case.entries for key in coordinates.values()):
            hits = {owner: (read_ids(case, path(owner, "layout/hit_ids")), case.read(key))
                    for owner, key in coordinates.items()}
    science, digests = settings(options), source_hashes(options)
    if science != meta["scientific_settings"] or digests != meta["sources"]:
        raise ValueError("MMS reference geometry or device inputs differ from the built case")
    identity = field_identity(science, digests)
    budget = BuildBudget(available_budget(options.memory_budget_bytes))
    fields = checkpoint_fields(options.metric, identity, directory / "tracing", budget,
                               expected_digest=meta["fitted_field_sha256"])
    if fields is None:
        raise FileNotFoundError("MMS requires the fitted evaluator from the case tracing checkpoint")
    layout = build_zernike_core_ring_layout(meta["resolution"], n_eta=meta["eta_planes"])
    edges = tuple(meta["owner_plane_offsets"])
    reference = _ReferenceSlabs(options.perpendicular, layout, edges, fields.provider, owner_ids)
    if hits is not None:
        print("MMS using the wall observations stored in the case", flush=True)
        return fields.evaluator, _flow(), reference, hits.__getitem__
    # Cases published before wall coordinates were stored use the original ray replay.
    print("MMS replaying the original ray calls on CPU", flush=True)
    _, wall = build_polygon(options.polygon, checkpoint_dir=directory/"tracing", metric_evaluator=fields.metric,
                field_table=fields.table, input_identity=identity, replay_only=True,
                memory_budget_bytes=budget.remaining("polygon"), log=lambda *_: None)
    owner_hits = {owner: ([], []) for owner in reference.owners}
    offset = 0
    for block in wall.blocks:
        launches = np.asarray(block[:, 0], dtype=np.int64) // layout.P
        for owner, (ids, rows) in owner_hits.items():
            begin, end = edges[owner:owner + 2]
            at = np.flatnonzero((launches >= begin) & (launches < end))
            if len(at):
                ids.append(offset + at)
                rows.append(np.asarray(block[at]))
        offset += len(block)
    owner_hits = {owner: (np.concatenate(ids) if ids else np.empty(0, np.int64),
                          np.concatenate(rows) if rows else np.empty((0, wall.shape[1])))
                  for owner, (ids, rows) in owner_hits.items()}
    return fields.evaluator, _flow(), reference, owner_hits.__getitem__
