"""Construct canonical AFC edge lists and a row-sharded diagonal from stiffness windows."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ..build_mesh import current_mesh
from ..operators.parallel.case_sparse import path


@partial(jax.jit, donate_argnums=(0,))
def _add_packet(diagonal, index, weight):
    return diagonal.at[index].add(weight, mode="drop")


def _owner_parts(ids, cuts):
    """Preserve canonical edge order within each destination."""
    if len(cuts) == 2:
        if len(ids):
            yield 0, slice(None)
        return
    owners = np.searchsorted(cuts[1:], ids, side="right")
    for peer in np.unique(owners):
        yield int(peer), owners == peer


def _write_parts(writer, key, parts, dtype):
    writer.write_chunks(key, (sum(map(len, parts)),), dtype, parts)


def _write_routes(writer, name, cuts, requests, budget, retained, group):
    size = len(requests)
    if size == 1:
        return dict(delta=(), width=0), 0
    stage = f"Limiter {name} exchange routes"
    # Allow for owner IDs, masks, slots and temporary indexing and sort buffers.
    scratch_per_request = 64
    remote = {}
    remote_bytes = 0
    written_bytes = 0
    for owner, blocks in enumerate(requests):
        for block in blocks:
            budget.require(scratch_per_request * len(block), stage, retained=retained + remote_bytes)
            for peer, index in _owner_parts(block, cuts):
                if peer != owner:
                    keys = np.unique(block[index])
                    remote.setdefault((owner, peer), []).append(keys)
                    remote_bytes += keys.nbytes
    for pair in remote:
        count = sum(map(len, remote[pair]))
        budget.require(scratch_per_request * count, stage, retained=retained + remote_bytes)
        # Replace each pair in place so its source chunks can be released.
        keys = np.unique(np.concatenate(remote[pair]))
        remote[pair] = keys
        remote_bytes += keys.nbytes - count * keys.itemsize
    delta = tuple(sorted({(p - q) % size for p, q in remote}))
    width = max(map(len, remote.values()), default=0)
    cap = int(np.diff(cuts).max())
    if delta:
        for owner, blocks in enumerate(requests):
            slots = []
            prefix = path(owner, group + "/" + name)
            for ids in blocks:
                budget.require(scratch_per_request * len(ids), stage,
                               retained=retained + remote_bytes + written_bytes)
                ix = ids - int(cuts[owner])
                for peer, where in _owner_parts(ids, cuts):
                    if peer != owner:
                        keys = remote[owner, peer]
                        base = cap + delta.index((owner - peer) % size) * width
                        ix[where] = base + np.searchsorted(keys, ids[where])
                result = ix.astype(np.int32, copy=False)
                slots.append(result)
                written_bytes += result.nbytes
            _write_parts(writer, prefix + "/slots", slots, np.int32)
            for d in delta:
                keys = remote.get(((owner + d) % size, owner))
                if keys is None:
                    values = np.empty(0, np.int32)
                else:
                    budget.require(2 * keys.nbytes, stage, retained=retained + remote_bytes + written_bytes)
                    values = (keys - int(cuts[owner])).astype(np.int32)
                written_bytes += values.nbytes
                writer.write(prefix + f"/send_{d}", values)
    return dict(delta=delta, width=width), written_bytes


class _ShardedDiagonal:
    """Accumulate bounded packets by destination device across CSR window boundaries."""
    def __init__(self, rows, devices, dtype, capacity):
        self.width = max(1, (rows + len(devices) - 1) // len(devices))
        self.capacity = capacity
        self.parts = [jnp.zeros(self.width, dtype, device=device) for device in devices]
        self.indices = np.empty((len(devices), capacity), np.int32)
        self.weights = np.empty((len(devices), capacity), dtype)
        self.used = [0] * len(devices)

    def add(self, rows, weights):
        # Topology comes from a single addressable CPU window. Only selected
        # values travel to the device that owns their destination rows.
        destinations = rows // self.width
        for peer in np.unique(destinations):
            take = destinations == peer
            local = rows[take] - peer * self.width
            values = weights[take]
            first = 0
            while first < len(local):
                start = self.used[peer]
                count = min(self.capacity - start, len(local) - first)
                self.indices[peer, start:start + count] = local[first:first + count]
                self.weights[peer, start:start + count] = values[first:first + count]
                first += count
                self.used[peer] += count
                if self.used[peer] == self.capacity:
                    self.flush(peer)

    def flush(self, peer):
        used = self.used[peer]
        if used:
            self.indices[peer, used:] = self.width
            self.weights[peer, used:] = 0
            device = self.parts[peer].device
            self.parts[peer].block_until_ready()
            # The packet buffers are refilled after dispatch. Give JAX its
            # own immutable copy even on a zero-copy CPU backend.
            ix = jax.device_put(self.indices[peer].copy(), device)
            values = jax.device_put(self.weights[peer].copy(), device)
            self.parts[peer] = _add_packet(self.parts[peer], ix, values)
            self.used[peer] = 0

    def write(self, writer, cuts, group):
        for peer in range(len(self.parts)):
            self.flush(peer)
        for owner, (start, stop) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            chunks = []
            while start < stop:
                peer, offset = divmod(int(start), self.width)
                size = min(self.width - offset, stop - start)
                chunks.append(self.parts[peer][offset:offset + size])
                start += size
            _write_parts(writer, path(owner, group+"/diagonal"), chunks, self.weights.dtype)


def write_limiter(writer, matrices, cuts, budget, *, group="limiter"):
    from ..operator_build.parallel.row_csr import RowCSR

    cuts = np.asarray(cuts)
    mesh = current_mesh()
    devices = list(mesh.devices.flat) if mesh is not None else [jax.local_devices(backend="cpu")[0]]
    dtype = np.dtype(matrices[0].dtype)
    rows = int(cuts[-1])
    available = budget.remaining("Limiter graph")
    # One immutable packet in flight and one refill buffer per device, plus
    # the window being scanned. Runtime edge lists are retained separately.
    diagonal_bytes = (rows + len(devices)) * dtype.itemsize
    packet_bytes = 64 + 3 * len(devices) * (4 + dtype.itemsize)
    # Leave most of a constrained budget for the growing, persistent edge lists.
    size = min(32768, max(1, max(A.nnz for A in matrices)),
               max(1, (available - diagonal_bytes) // (8 * packet_bytes)))
    workspace = diagonal_bytes + size * packet_bytes
    budget.require(workspace, "Limiter diagonal and packets")
    diagonal = _ShardedDiagonal(rows, devices, dtype, size)
    entries, targets, right, reverse = ([[] for _ in matrices] for _ in range(4))
    prefix = 0
    edge_bytes = 8 if len(matrices) == 1 else 16
    for owner, matrix in enumerate(matrices):
        if not hasattr(matrix, "device_windows"):
            matrix = RowCSR.from_blocks(matrix.shape[1], [matrix])
        offset = 0
        for start, _, ptr, cols, data in matrix.device_windows():
            # These are local CPU views of one producing shard, including for
            # very large matrices. No whole-matrix assembly or device gather.
            ptr, cols, data = map(np.asarray, (ptr, cols, data))
            for first in range(0, len(cols), size):
                col = cols[first:first + size]
                values = data[first:first + size]
                at = np.arange(first, first + len(col), dtype=np.int32)
                row = np.searchsorted(ptr[1:], at, side="right").astype(np.int32)
                row += int(cuts[owner]) + start
                positive = (col > row) & (values > 0)
                budget.require(workspace + ptr.nbytes, "Scanning limiter stiffness",
                               retained=edge_bytes * (prefix + np.count_nonzero(positive)))
                source = positive | (col == row)
                diagonal.add(row[source], values[source])
                j = col[positive]
                if len(j):
                    diagonal.add(j, values[positive])
                    entries[owner].append(at[positive] + offset)
                    targets[owner].append(j)
                    if len(matrices) == 1:
                        right[owner].append(j)
                    else:
                        ids = np.arange(prefix, prefix + len(j), dtype=np.int32)
                        for peer, index in _owner_parts(j, cuts):
                            right[peer].append((j[index] - int(cuts[peer])).astype(np.int32, copy=False))
                            reverse[peer].append(ids[index])
                    prefix += len(j)
            offset += len(cols)

    counts = [sum(map(len, blocks)) for blocks in targets]
    ends = [sum(map(len, blocks)) for blocks in right]
    for owner in range(len(matrices)):
        for key, blocks in (("entries", entries[owner]), ("right", right[owner])):
            _write_parts(writer, path(owner, group+"/" + key), blocks, np.int32)
    diagonal.write(writer, cuts, group)
    del diagonal
    meta = dict(edge_capacity=max(1, max(counts)), end_capacity=max(1, max(ends)))
    retained = edge_bytes * prefix + diagonal_bytes
    meta["forward"], forward_bytes = _write_routes(writer, "forward", cuts, targets, budget, retained, group)
    meta["reverse"], _ = _write_routes(writer, "reverse", np.r_[0, np.cumsum(counts)], reverse,
                                        budget, retained + forward_bytes, group)
    writer.metadata[group] = meta
