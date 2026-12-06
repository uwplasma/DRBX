"""Route nodal transpose entries into canonical destination-owner CSR windows."""
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from ..build_mesh import current_mesh
from ..operator_build.parallel.row_csr import RowCSR
from ..operators.parallel.case_sparse import write_matrix


def _same_pattern(left, right):
    """A shared permutation requires identical logical windows and CSR structure."""
    for a, b in zip(left, right, strict=True):
        if a.shape != b.shape or a.nnz != b.nnz:
            return False
        aw, bw = list(a.device_windows()), list(b.device_windows())
        if len(aw) != len(bw):
            return False
        for x, y in zip(aw, bw, strict=True):
            if x[:2] != y[:2] or any(
                    i is not j and not np.array_equal(i, j)
                    for i, j in zip(x[2:4], y[2:4], strict=True)):
                return False
    return True


@jax.jit
def _take(data, order):
    return jnp.take(data, order, mode="clip")


@jax.jit
def _take_scaled(data, order, mass, rows):
    # Keep the forward operator's exact reciprocal-then-multiply convention.
    return _take(data, order) * (1. / _take(mass, rows))


def _workspace(matrices, value_bytes):
    count = sum(m.nnz for m in matrices)
    largest = max((len(cols) for m in matrices for _, _, _, cols, _ in m.device_windows()), default=0)
    # At most one sparse (row, count) pair and one canonical source column
    # per retained coefficient tuple. Include histogram, CSC and CSR pointers.
    resident = count * (12 + value_bytes) + 32 * matrices[0].shape[1]
    source_scratch = largest * (32 + 2 * value_bytes)
    return resident, source_scratch


def _destinations(matrices, cuts, capacity):
    """Partition actual incoming entries, including nonsymmetric sparse graphs."""
    n = matrices[0].shape[1]
    incoming = np.zeros(n, np.int64)
    for matrix in matrices:
        for _, _, _, cols, _ in matrix.device_windows():
            np.add.at(incoming, np.asarray(cols), 1)
    offsets = np.zeros(n + 1, np.int64)
    np.cumsum(incoming, out=offsets[1:])
    ends, owners = [0], []
    for owner, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        if offsets[hi] - offsets[lo] > np.iinfo(np.int32).max:
            raise ValueError("Nodal transpose owner exceeds the 32-bit sparse index limit")
        start = int(lo)
        while start < hi:
            stop = int(np.searchsorted(offsets, offsets[start] + capacity, side="right")) - 1
            start = min(int(hi), max(start + 1, stop))
            ends.append(start)
            owners.append(owner)
    return np.asarray(ends, np.int64), owners, int(incoming.max(initial=0))


def _collect_parts(blocks, masses, cuts, bounds, owners, in_flight):
    """Count-transpose one source's integer topology and route its coefficients."""
    devices = tuple(current_mesh().devices.flat)
    parts = [[] for _ in owners]
    outstanding = deque()
    for owner, matrices in enumerate(zip(*blocks, strict=True)):
        windows = [m.device_windows() for m in matrices]
        for items in zip(*windows, strict=True):
            start, stop, ptr, columns, _ = items[0]
            if not len(columns):
                continue
            if len(outstanding) == in_flight:
                jax.block_until_ready(outstanding.popleft())
            # CSR -> CSC is a stable counting transpose. The output stores
            # indices into this source window. Only integer topology reaches
            # the controller, with one bounded source window active at a time.
            source = sparse.csr_matrix(
                (np.arange(len(columns), dtype=np.int32), np.asarray(columns), np.asarray(ptr)),
                shape=(stop - start, int(bounds[-1])))
            target = source.tocsc()
            spans = target.indptr[bounds]
            order, rows = target.data, target.indices
            arrays = []
            for item, mass in zip(items, masses, strict=True):
                data = item[-1]
                device = data.device
                permutation = jax.device_put(order, device)
                if mass is None:
                    arrays.append(_take(data, permutation))
                else:
                    h = jax.device_put(mass[owner][start:stop], device)
                    arrays.append(_take_scaled(data, permutation, h, jax.device_put(rows, device)))
            pending = []
            for index in np.flatnonzero(np.diff(spans)):
                a, b = map(int, spans[index:index+2])
                lo, hi = bounds[index:index+2]
                device = devices[index % len(devices)]
                counts = np.diff(target.indptr[lo:hi+1])
                occupied = np.flatnonzero(counts).astype(np.int32)
                cols = jax.device_put(rows[a:b] + np.int32(int(cuts[owner]) + start), device)
                pieces = [jax.device_put(x[a:b], device) for x in arrays]
                parts[index].append((occupied, counts[occupied], cols, pieces))
                pending.append((cols, pieces))
            outstanding.append(pending)
    for pending in outstanding:
        jax.block_until_ready(pending)
    return parts


def _stitch(parts, size, device, dtypes):
    """Merge each source's sorted row segments at disjoint canonical offsets."""
    counts = np.zeros(size, np.int32)
    for occupied, lengths, _, _ in parts:
        counts[occupied] += lengths
    ptr = np.zeros(size + 1, np.int32)
    np.cumsum(counts, out=ptr[1:])
    pointer = jax.device_put(ptr, device)
    if not parts:
        return (pointer, jnp.empty(0, jnp.int32, device=device),
                [jnp.empty(0, dtype, device=device) for dtype in dtypes])
    if len(parts) == 1:
        return pointer, parts[0][2], parts[0][3]
    order = np.empty(int(ptr[-1]), np.int32)
    cursors = ptr[:-1].copy()
    offset = 0
    for occupied, length, columns, _ in parts:
        local = np.zeros_like(length)
        np.cumsum(length[:-1], out=local[1:])
        positions = np.arange(len(columns), dtype=np.int32)
        slots = positions + np.repeat(cursors[occupied] - local, length)
        order[slots] = offset + positions
        cursors[occupied] += length
        offset += len(columns)
    permutation = jax.device_put(order, device)
    columns = _take(jnp.concatenate([p[2] for p in parts]), permutation)
    values = [_take(jnp.concatenate(pieces), permutation)
              for pieces in zip(*(p[3] for p in parts), strict=True)]
    return pointer, columns, values


def _transpose(blocks, masses, cuts, budget, retained):
    stage = "Routing nodal transpose windows"
    value_bytes = sum(m[0].dtype.itemsize for m in blocks)
    resident, source = _workspace(blocks[0], value_bytes)
    room = min(budget.remaining(stage), budget.limit - retained)
    per_entry = 40 + 3 * value_bytes
    budget.require(resident + source, stage, retained=retained)
    capacity = max(1, min(1 << 20, (room - resident) // per_entry))
    bounds, owners, degree = _destinations(blocks[0], cuts, capacity)
    count = sum(m.nnz for m in blocks[0])
    # A single dense row may exceed the target. It must stay in one CSR window.
    largest = min(count, max(capacity, degree))
    budget.require(resident + max(source, per_entry * largest), stage, retained=retained)
    in_flight = max(1, min(current_mesh().size, (room - resident) // max(1, source)))
    parts = _collect_parts(blocks, masses, cuts, bounds, owners, in_flight)
    devices = tuple(current_mesh().devices.flat)
    result = [[[] for _ in family] for family in blocks]
    for index, owner in enumerate(owners):
        lo, hi = map(int, bounds[index:index+2])
        device = devices[index % len(devices)]
        ptr, cols, values = _stitch(parts[index], hi - lo, device, [m[owner].dtype for m in blocks])
        jax.block_until_ready((cols, values))
        parts[index].clear()
        for banks, data in zip(result, values, strict=True):
            banks[owner].append((lo - cuts[owner], hi - cuts[owner], ptr, cols, data))
    return [[RowCSR(matrix.shape, chunks, matrix.dtype)
             for matrix, chunks in zip(matrices, banks, strict=True)]
            for matrices, banks in zip(blocks, result, strict=True)]


def write_nodal_transposes(writer, parallel, cuts, patterns, budget, retained):
    forward = [q["C"] for q in parallel]
    stiffness = [q["K_N"] for q in parallel]
    masses = [q["H"] for q in parallel]
    # Paired routing keeps the index buffers shared and holds two final value
    # arrays. Under a smaller budget, release CT before beginning BT.
    room = min(budget.remaining("Routing nodal transpose windows"), budget.limit - retained)
    value_bytes = forward[0].dtype.itemsize + stiffness[0].dtype.itemsize
    resident, source = _workspace(forward, value_bytes)
    worst_degree = min(forward[0].shape[1], sum(m.nnz for m in forward))
    paired_workspace = resident + max(source, worst_degree * (40 + 3 * value_bytes))
    if paired_workspace <= room and _same_pattern(forward, stiffness):
        left, right = _transpose([forward, stiffness], [None, masses], cuts, budget, retained)
        write_matrix(writer, "parallel/nodal/CT", left, cuts, patterns=patterns)
        write_matrix(writer, "parallel/nodal/BT", right, cuts, patterns=patterns)
    else:
        for name, matrices, mass in (("CT", forward, None), ("BT", stiffness, masses)):
            result, = _transpose([matrices], [mass], cuts, budget, retained)
            write_matrix(writer, "parallel/nodal/" + name, result, cuts, patterns=patterns)
            del result
