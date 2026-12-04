"""Route nodal transpose entries directly into canonical destination-owner CSR rows."""
import numpy as np
from scipy import sparse

from ..operators.parallel.case_sparse import finish_matrix, path, write_matrix_owner


def _count_destinations(slabs, nodes, batch):
    """Count destination rows and remember which batches can reach each owner."""
    counts = np.zeros(nodes, np.int64)
    batches = []
    for source, slab in enumerate(slabs):
        for start in range(0, slab.nnz, batch):
            stop = min(start + batch, slab.nnz)
            cols = slab.indices[start:stop]
            # Owner slabs and their forward rows have canonical order. Stable fill
            # in this same sequence produces strictly increasing transpose columns.
            np.add.at(counts, cols, 1)
            batches.append((source, start, stop, int(cols.min()), int(cols.max())))
    return counts, batches


def _owner_batches(batches, lo, hi, batch):
    for source, start, stop, minimum, maximum in batches:
        if maximum >= lo and minimum < hi:
            for first in range(start, stop, batch):
                yield source, first, min(first + batch, stop), minimum >= lo and maximum < hi


def _owner_rows(slabs, masses, cuts, counts, batches, owner, batch):
    lo, hi = cuts[owner:owner+2]
    indptr = np.empty(hi - lo + 1, np.int32)
    indptr[0] = 0
    np.cumsum(counts[lo:hi], out=indptr[1:])
    cursor = indptr[:-1].copy()
    indices = np.empty(indptr[-1], np.int32)
    values = np.empty(indptr[-1], slabs[0].dtype)
    windows = _owner_batches(batches, lo, hi, batch) if len(values) else ()
    for source, start, stop, entirely_owned in windows:
        matrix = slabs[source]
        columns = matrix.indices[start:stop]
        if entirely_owned:
            positions = np.argsort(columns, kind="stable")
        else:
            owned = np.flatnonzero((columns >= lo) & (columns < hi))
            if not len(owned):
                continue
            positions = owned[np.argsort(columns[owned], kind="stable")]
        dest = columns[positions] - lo
        first = np.r_[0, np.flatnonzero(dest[1:] != dest[:-1]) + 1]
        lengths = np.diff(np.r_[first, len(dest)])
        distinct = dest[first]
        slots = np.arange(len(dest)) + np.repeat(cursor[distinct] - first, lengths)
        offsets = positions + start
        source_rows = np.searchsorted(matrix.indptr[1:], offsets.astype(matrix.indptr.dtype, copy=False), side="right")
        data = matrix.data[offsets]
        if masses is not None:
            # Match diag(1/H) @ K_N before transpose, including reciprocal rounding.
            data *= 1.0 / masses[source][source_rows]
        indices[slots] = source_rows + cuts[source]
        values[slots] = data
        cursor[distinct] += lengths
    return sparse.csr_matrix((values, indices, indptr), shape=(hi - lo, cuts[-1]))


def write_nodal_transposes(writer, parallel, cuts, patterns, budget, retained, *, batch=131072):
    """Write CT and BT for one destination owner at a time, with bounded scatter buffers."""
    sources = [[q[key] for q in parallel] for key in ("C", "K_N")]
    max_batch = min(batch, max(s.nnz for slabs in sources for s in slabs))
    # Keep a coarse routing index even when the scatter has to use very small
    # batches. Its size depends only on the input structure.
    routing_window = 131072
    chunks = sum((m.nnz + routing_window - 1) // routing_window for slabs in sources for m in slabs)
    base = retained + 16 * int(cuts[-1]) + 256 * chunks
    if len(parallel) > 1:
        base += int(cuts[-1]) * (12 + 16 * len(parallel))
    budget.require(base - retained, "Nodal transpose count and routing", retained=retained)
    plans = [_count_destinations(slabs, cuts[-1], routing_window) for slabs in sources]
    names = ("parallel/nodal/CT", "parallel/nodal/BT")
    received = [{}, {}]
    maxima = [0, 0]
    for owner, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        # Keep patterns for this owner through both transposes. Release new
        # patterns after writing BT; prior owners' products stay on disk.
        local = {k:list(v) for k,v in patterns.items() if k[0] == owner}
        pattern_bytes = 0
        for i, (counts, batches) in enumerate(plans):
            nnz = int(counts[lo:hi].sum())
            if nnz > np.iinfo(np.int32).max:
                raise ValueError("Nodal transpose owner exceeds the 32-bit sparse index limit")
            stage = f"Nodal transpose owner {owner}"
            fixed = 12 * nnz + 12 * (hi-lo+1)
            room = min(budget.limit - base - pattern_bytes, budget.remaining(stage))
            minimum = fixed + (112 if nnz else 0)
            budget.require(minimum, stage, retained=base + pattern_bytes)
            scatter = max(1, min(max_batch, (room - fixed) // 112))
            masses = [q["H"] for q in parallel] if i else None
            mat = _owner_rows(sources[i], masses, cuts, counts, batches, owner, scatter)
            write_matrix_owner(writer, names[i], owner, mat, cuts, received[i], patterns=local)
            maxima[i] = max(maxima[i], nnz)
            prefix = path(owner, names[i]) + "/"
            pattern_bytes += sum(values.nbytes for candidates in local.values()
                                 for key, values in candidates if key.startswith(prefix))
            del mat
    for name, routes, nnz in zip(names, received, maxima):
        finish_matrix(writer, name, cuts, routes, nnz)
