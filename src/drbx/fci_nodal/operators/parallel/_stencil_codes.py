"""Factor bounded sparse index windows on the device that owns their rows."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from ...build_mesh import current_mesh


@partial(jax.jit, static_argnames=("width",))
def _classify(ptr, cols, width):
    slot = jnp.arange(width)
    dense = jnp.where(slot < jnp.diff(ptr)[:, None], cols[jnp.minimum(ptr[:-1, None] + slot, len(cols) - 1)], -1)
    # The hash groups likely matches cheaply. Comparing every column keeps
    # collisions exact. If a collision splits repeated supports, the global
    # exact-key merge still assigns them the same canonical code.
    h = jnp.sum((dense.astype(jnp.uint32) + 1) * ((slot.astype(jnp.uint32) + 3) ** 3), axis=1, dtype=jnp.uint32)
    order = jnp.argsort(h, stable=True)
    rows = dense[order]
    first = jnp.r_[True, jnp.any(rows[1:] != rows[:-1], axis=1)]
    representatives, inverse = _first_indices(order, first)
    return dense[representatives], inverse, first.sum(dtype=jnp.int32)


def _first_indices(order, first):
    n = len(order)
    group = jnp.cumsum(first, dtype=jnp.int32) - 1
    by_first = jnp.argsort(jnp.where(first, order, n), stable=True)
    dest = jnp.where(first[by_first], group[by_first], n)
    rank = jnp.zeros(n, jnp.int32).at[dest].set(jnp.arange(n, dtype=jnp.int32), mode="drop")
    inverse = jnp.zeros(n, jnp.int32).at[order].set(rank[group])
    return order[by_first], inverse


@jax.jit
def _classify_owners(owners):
    order = jnp.argsort(owners, stable=True)
    sorted_owners = owners[order]
    first = jnp.r_[True, sorted_owners[1:] != sorted_owners[:-1]]
    representatives, inverse = _first_indices(order, first)
    return owners[representatives], inverse, first.sum(dtype=jnp.int32)


def _register(patterns, offsets, row):
    key = np.ascontiguousarray(row, dtype=np.int32).tobytes()
    index = patterns.get(key)
    if index is None:
        index = len(patterns)
        patterns[key] = index
        offsets.append(offsets[-1] + len(key) // 4)
        if offsets[-1] > np.iinfo(np.int32).max:
            raise ValueError("Shared face stencil table exceeds the 32-bit sparse index limit")
    return index


def _owner_codes(matrix, patterns, offsets, budget, retained):
    # Unpruned cubic faces use the same ordered fit columns for every
    # evaluation at a physical owner. Their values remain in the CSR windows.
    known = {}
    for chunk in matrix.stencil_owner_chunks:
        first = 0
        while first < len(chunk):
            stop = min(first + 4096, len(chunk))
            if budget is not None:
                held = retained + 352 * len(patterns) + 4 * offsets[-1] + 112 * len(known)
                budget.require(320, "Shared face support owners", retained=held)
                room = min(budget.remaining("Shared face support owners"), budget.limit - held)
                stop = min(stop, first + max(1, room // 320))
            owners = jnp.asarray(chunk[first:stop])
            representatives, inverse, count = _classify_owners(owners)
            canonical = np.zeros(len(owners), np.int32)
            for i, owner in enumerate(np.asarray(representatives[:int(count)])):
                owner = int(owner)
                if owner not in known:
                    known[owner] = _register(patterns, offsets, matrix.stencil_supports(owner))
                canonical[i] = known[owner]
            yield jax.device_put(canonical, owners.device)[inverse]
            first = stop


def _supports(matrix):
    if hasattr(matrix, "device_windows"):
        for _, _, ptr, cols, _ in matrix.device_windows():
            yield ptr, cols
    else:
        yield matrix.indptr, matrix.indices


def stencil_codes(matrix, patterns, offsets, budget, retained):
    if matrix.shape[1] > np.iinfo(np.int32).max:
        raise ValueError("Face stencils exceed the 32-bit sparse column limit")
    if hasattr(matrix, "stencil_owner_chunks"):
        yield from _owner_codes(matrix, patterns, offsets, budget, retained)
        return
    mesh = current_mesh()
    devices = tuple(mesh.devices.flat) if mesh is not None else (jax.local_devices()[0],)
    for window, (ptr, cols) in enumerate(_supports(matrix)):
        device = cols.device if isinstance(cols, jax.Array) else devices[window % len(devices)]
        first = 0
        while first < len(ptr) - 1:
            stop = min(first + 4096, len(ptr) - 1)
            pointers = ptr[first:stop + 1]
            xp = jnp if isinstance(pointers, jax.Array) else np
            longest = int(xp.max(xp.diff(pointers)))
            width = 1 << (max(longest, 1) - 1).bit_length()
            if budget is not None:
                held = retained + 352 * len(patterns) + 4 * offsets[-1]
                per_row = 32 * width + 384
                budget.require(per_row, "Shared face stencil grouping", retained=held)
                room = min(budget.remaining("Shared face stencils"), budget.limit - held)
                stop = min(stop, first + max(1, room // per_row))
                pointers = ptr[first:stop + 1]
            if first == 0 and stop == len(ptr)-1:
                lo, hi = 0, len(cols)
            else:
                lo, hi = int(pointers[0]), int(pointers[-1])
            local = jax.device_put(pointers, device).astype(jnp.int32) - lo
            indices = (jax.device_put(cols[lo:hi], device).astype(jnp.int32) if hi > lo
                       else jnp.zeros(1, dtype=jnp.int32, device=device))
            # The packed nnz varies with the layout at the core/ring seam.
            # Bucket its length so the grouping kernel is reused by each shard.
            capacity = 1 << (len(indices) - 1).bit_length()
            if len(indices) != capacity:
                indices = jnp.pad(indices, (0, capacity - len(indices)))
            supports, inverse, count = _classify(local, indices, width)
            distinct = np.asarray(supports[:int(count)])
            canonical = np.zeros(len(inverse), np.int32)
            for i, row in enumerate(distinct):
                canonical[i] = _register(patterns, offsets, row[row >= 0])
            yield jax.device_put(canonical, device)[inverse]
            first = stop


def index_blocks(patterns):
    """Stream the distinct supports in canonical insertion order."""
    pending = bytearray()
    for index in patterns:
        pending.extend(index)
        if len(pending) >= 1 << 20:
            yield np.frombuffer(pending, dtype=np.int32)
            pending = bytearray()
    if pending:
        yield np.frombuffer(pending, dtype=np.int32)
