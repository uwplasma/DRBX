"""Construct owner-local parallel operators from in-memory indexed geometry."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor

from ...case.budget import BuildBudget
from ...operators.parallel.geometry_io import Layout
from ...operators.parallel.weights import FitTable, POWERS
from .face_operators import csr_rows, face_leaf
from .indexed_partials import Tree
from .jump_records import group_keys, select
from .mass import wall_batch
from .weights import WallExpandedBlockFit


def _array_bytes(value):
    if sparse.issparse(value):
        return value.data.nbytes + value.indices.nbytes + value.indptr.nbytes
    if isinstance(value, dict):
        return sum(_array_bytes(array) for array in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_array_bytes(array) for array in value)
    return value.nbytes


def _routes(geometry, layout):
    used = np.zeros(layout.period_nodes, bool)
    wall = geometry.wall
    wall_keys = np.unique(wall[:, 0].astype(np.int64) % len(used))
    used[wall_keys] = True
    by_plane = [[] for _ in range(layout.eta_planes)]
    for lo, hi in geometry.ranges("faces"):
        own = geometry.read("faces", lo, hi)[:, :2].astype(np.int64)
        used[own % layout.period_nodes] = True
        planes = own[:, 0] // layout.P
        for plane in np.unique(planes):
            by_plane[plane].append(lo + np.flatnonzero(planes == plane))
    return np.flatnonzero(used), wall_keys, [
        np.concatenate(ids) if ids else np.empty(0, np.int64) for ids in by_plane]


class _Faces:
    def __init__(self, geometry):
        self.geometry = geometry

    def __getitem__(self, selection):
        return self.geometry.read("faces", selection.start, selection.stop)


def _face_matrices(geometry, layout, options, table, budget, retained):
    # Preserve the binary reduction order of numerical shards independently of
    # worker completion order. At most one outstanding shard per worker.
    workspace = min(geometry.shape("faces")[0], options.face_chunk) * table.width * 512
    budget.require(workspace, "One face assembly batch", retained=retained)
    headroom = min(budget.limit - retained, budget.remaining("Face assembly"))
    workers = min(options.workers, max(1, headroom // max(1, workspace)))
    windows = [(a, min(a + 256, b)) for first, b in zip(layout.plane_offsets[:-1], layout.plane_offsets[1:])
               for a in range(first, b, 256)]
    reducers = [{name: Tree() for name in ("C", "K", "H0")} for _ in windows]
    faces = _Faces(geometry)

    def assemble(bounds):
        return face_leaf(*bounds, options, faces, table)

    tree_bytes = largest_tree = 0
    def reduce_leaf(leaf):
        nonlocal tree_bytes, largest_tree
        leaf_bytes = sum(value.nbytes for value in leaf.values())
        # Subsetting and a CSR addition can each create remapped copies of a window.
        budget.require(4 * (leaf_bytes + largest_tree), "Face reduction",
                       retained=retained + tree_bytes + leaf_bytes)
        for (a, b), block in zip(windows, reducers, strict=True):
            for key, value in leaf.items():
                loc = np.searchsorted(value.rows, [a, b])
                tree = block[key]
                prior = tree.nbytes
                tree.push(value.subset(a, b) if loc[1] > loc[0] else None)
                tree_bytes += tree.nbytes - prior
                largest_tree = max(largest_tree, tree.nbytes)

    tasks = geometry.ranges("faces", options.shard_rows)
    if workers == 1:
        for bounds in tasks:
            budget.require(workspace, "Next face assembly batch", retained=retained + tree_bytes)
            reduce_leaf(assemble(bounds))
    else:
        with ThreadPoolExecutor(workers) as pool:
            pending = deque()
            for bounds in tasks:
                # A prior shard may have filled a reduction tree. Drain pending work
                # in canonical order and shrink concurrency as those trees grow.
                while pending and (len(pending) == workers or
                        (len(pending) + 1) * workspace > budget.limit - retained - tree_bytes):
                    reduce_leaf(pending.popleft().result())
                budget.require(workspace, "Next face assembly batch", retained=retained + tree_bytes)
                pending.append(pool.submit(assemble, bounds))
            while pending:
                reduce_leaf(pending.popleft().result())
    budget.require(4 * largest_tree + layout.nodes * 8, "Face matrix assembly",
                   retained=retained + tree_bytes)
    c, k = [], []
    h = np.zeros(layout.nodes)
    for (a, b), block in zip(windows, reducers, strict=True):
        for key, dest in (("C", c), ("K", k)):
            part = block.pop(key).total()
            dest.append(sparse.csr_matrix((b - a, layout.nodes)) if part is None
                        else csr_rows(part, a, b, layout.nodes))
        mass = block.pop("H0").total()
        if mass is not None:
            h[mass.rows] = mass.value
    stack_bytes = _array_bytes(c) + _array_bytes(k)
    budget.require(stack_bytes, "Stacked face matrices", retained=retained + stack_bytes + h.nbytes)
    return sparse.vstack(c, format="csr"), sparse.vstack(k, format="csr"), h


def _wall_plane(evaluator, table, layout, plane, wall, h0, budget, retained):
    begin, size = int(layout.plane_offsets[plane]), layout.P
    rows = []
    # Wall interpolation rows and their stack coexist until the local mass is formed.
    budget.require(2 * len(wall) * (table.width * 12 + 8)
                   + min(1024, len(wall)) * table.width * 224,
                   "Wall interpolation", retained=retained)
    ratio = np.empty(len(wall))
    for lo in range(0, len(wall), 1024):
        sl = slice(lo, lo + 1024)
        r, ratio[sl] = wall_batch(evaluator, table, layout, wall[sl], begin, size)
        rows.append(r)
    r = sparse.vstack(rows, format="csr") if rows else sparse.csr_matrix((0, size))
    weights = wall[:, 6] * wall[:, 8]
    mass = h0 + r.T @ weights
    if np.any(mass <= 0) or not np.isfinite(mass).all():
        raise ArithmeticError("Parallel mass must be finite and positive")
    active = np.unique(r.indices[r.data != 0])
    block = None
    if active.size:
        budget.require(64 * len(active)**2, "Wall mass factor",
                       retained=retained + _array_bytes(r) + _array_bytes(rows))
        m = (sparse.diags(mass) - r.T @ sparse.diags(weights) @ r).tocsr()
        dense = m[active][:, active].toarray()
        np.linalg.cholesky(dense / np.sqrt(mass[active, None] * mass[None, active]))
        lu, piv = lu_factor(dense)
        block = (active, lu, piv)
    global_rows = sparse.csr_matrix((r.data, r.indices + begin, r.indptr), shape=(len(wall), layout.nodes))
    return mass, global_rows, ratio, block


def _pair_batches(geometry, layout, ids, budget, retained):
    """Keep each numerical pair intact even when a whole plane cannot fit."""
    available = min(budget.remaining("Face quadrature"), budget.limit - retained)
    if len(ids) * 768 <= available:
        yield ids
        return
    # Route on the four integer group keys before materializing expensive face rows.
    # The last sort component within a group is its canonical source ordinal.
    routing = len(ids) * 112
    budget.require(routing + 768, "Face pair routing", retained=retained)
    keys = np.empty((len(ids), 4), dtype=np.int64)
    tile = max(1, min(32000, (available - routing) // 768))
    for first in range(0, len(ids), tile):
        sl = slice(first, first + tile)
        idx = ids[sl]
        keys[sl] = group_keys(geometry.take("faces", idx),
                               geometry.take("face_splice_provenance", idx), layout.N)
    order = np.lexsort((ids, *keys.T[::-1]))
    ordered = keys[order]
    boundaries = np.r_[0, np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)) + 1, len(ids)]
    del keys, ordered
    route_bytes = order.nbytes + boundaries.nbytes
    group = 0
    while group < len(boundaries) - 1:
        available = min(budget.remaining("Face quadrature"), budget.limit - retained - route_bytes)
        first = int(boundaries[group])
        last_group = np.searchsorted(boundaries, first + available // 768, side="right") - 1
        if last_group <= group:
            needed = 768 * int(boundaries[group + 1] - first)
            raise MemoryError(f"One face pair requires approximately {needed} bytes, available {available}")
        yield ids[order[first:boundaries[last_group]]]
        group = last_group


def _records(geometry, layout, table, plane_ids, budget, retained):
    selected, mus = [], []
    kept = 0
    for plane in plane_ids:
        for ids in _pair_batches(geometry, layout, plane, budget, retained + kept):
            faces = geometry.take("faces", ids)
            keys = group_keys(faces, geometry.take("face_splice_provenance", ids), layout.N)
            chosen, mu, _ = select(faces, keys, ids, 2)
            selected.append(chosen)
            mus.append(mu)
            kept += chosen.nbytes + mu.nbytes
    budget.require(3 * kept, "Ordered quadrature rows", retained=retained + kept)
    selected, mus = np.concatenate(selected), np.concatenate(mus)
    order = np.argsort(selected)
    selected = selected[order]
    # Both interpolation sides and their final CSR stacks may coexist.
    stencil_bytes = len(selected) * (table.width * 12 + 8)
    per_row = table.width * 224
    budget.require(4 * stencil_bytes + min(len(selected), 1) * per_row,
                   "Face interpolation stencils", retained=retained + 3 * kept)
    space = min(budget.remaining("Face interpolation"), budget.limit - retained - 3 * kept)
    chunk = max(1, min(8192, (space - 4 * stencil_bytes) // max(1, per_row)))
    sides = ([], [])
    ell = np.empty(len(selected))
    for first in range(0, len(selected), chunk):
        sl = slice(first, first + chunk)
        faces = geometry.take("faces", selected[sl])
        ell[sl] = faces[:, 9]
        for side, foot in enumerate((slice(5, 7), slice(7, 9))):
            _, values, cols, valid = table.evaluate(faces[:, side].astype(np.int64), faces[:, foot])
            matrix = sparse.csr_matrix((values[valid], cols[valid], np.r_[0, np.cumsum(valid.sum(1))]),
                                       shape=(len(faces), layout.nodes))
            matrix.sum_duplicates()
            matrix.sort_indices()
            sides[side].append(matrix)
    left, right = (sparse.vstack(rows, format="csr") if rows else sparse.csr_matrix((0, layout.nodes))
                   for rows in sides)
    return dict(face_ids=selected, mu=mus[order], ell=ell, L=left, R=right)


def build_parallel(options, geometry, evaluator, edges, *, memory_budget_bytes):
    layout = Layout.from_options(options)
    budget = BuildBudget(memory_budget_bytes)
    face_count = geometry.shape("faces")[0]
    budget.require(16 * face_count + 480 * min(face_count, 32000) + 24 * len(geometry.wall)
                   + layout.period_nodes * 24, "Face routing")
    used, wall_keys, routed = _routes(geometry, layout)
    allowed = np.broadcast_to(True, (layout.symmetry_period_planes, layout.P))
    route_bytes = _array_bytes(routed) + used.nbytes + wall_keys.nbytes
    width = min(layout.P, max((*options.support_widths, *options.expand_widths)))
    # Live per-key fit coefficients and trees coexist with the padded C and Vt tables.
    fit_peak = len(used) * (8 * width * (3 * len(POWERS) + 2) + 1536)
    budget.require(fit_peak + 8 * layout.period_nodes, "Cubic fit table", retained=route_bytes)
    fit = WallExpandedBlockFit(layout, allowed, options.support_widths, options.expand_widths,
                               trace_owners=[divmod(int(k), layout.P) for k in wall_keys])
    table = FitTable(fit, used)
    del fit
    retained = route_bytes + sum(array.nbytes for array in vars(table).values()
                                 if isinstance(array, np.ndarray))
    c, k, h0 = _face_matrices(geometry, layout, options, table, budget, retained)
    retained += _array_bytes((c, k, h0))
    wall = geometry.wall
    wall_planes = wall[:, 0].astype(np.int64) // layout.P
    retained += wall_planes.nbytes
    owners = []
    for a, b in zip(edges[:-1], edges[1:]):
        nodes = slice(a * layout.P, b * layout.P)
        out = _records(geometry, layout, table, routed[a:b], budget, retained)
        plane_bytes = _array_bytes(out)
        masses, rows, ratios, order, blocks = [], [], [], [], []
        for plane in range(a, b):
            ids = np.flatnonzero(wall_planes == plane)
            offset = plane * layout.P
            mass, rw, ratio, block = _wall_plane(evaluator, table, layout, plane, wall[ids],
                    h0[offset:offset + layout.P], budget, retained + plane_bytes)
            if block is not None:
                active, lu, piv = block
                blocks.append((active + (plane - a) * layout.P, lu, piv))
            plane_bytes += _array_bytes((mass, rw, ratio, ids)) + (_array_bytes(block) if block is not None else 0)
            masses.append(mass)
            rows.append(rw)
            ratios.append(ratio)
            order.append(ids)
        matrix_bytes = sum(int(m.indptr[nodes.stop] - m.indptr[nodes.start]) * (m.data.itemsize + m.indices.itemsize)
                           + (nodes.stop - nodes.start + 1) * m.indptr.itemsize for m in (c, k))
        budget.require(2 * _array_bytes(rows) + matrix_bytes + sum(map(len, order)) * 128,
                       "Owner parallel output", retained=retained + plane_bytes)
        ids = np.concatenate(order)
        perm = np.argsort(ids)
        ids = ids[perm]
        out.update(C=c[nodes], K_N=k[nodes], H=np.concatenate(masses), wall_ids=ids, wall=wall[ids],
                   Rwall=sparse.vstack(rows, format="csr")[perm], blocks=blocks,
                   area_ratio=np.concatenate(ratios)[perm])
        owners.append(out)
        retained += _array_bytes(out)
    budget.require(sum(len(out["face_ids"]) for out in owners) * 24,
                   "Parallel row ordinals", retained=retained)
    all_ids = np.sort(np.concatenate([out["face_ids"] for out in owners]))
    for out in owners:
        out["record_ids"] = np.searchsorted(all_ids, out["face_ids"])
    return owners
