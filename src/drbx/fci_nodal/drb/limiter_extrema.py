"""Neighbourhood extrema over disjoint power-of-two intervals of CSR columns."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def interval_indices(indptr, columns, width):
    """Cover rows by dyadic intervals and group by padded reduction width.

    Each group reduces independently without atomic updates. The permutation
    restores the original CSR row order, including empty rows.
    """
    if len(indptr) < 2:
        empty = np.empty(0, dtype=np.int32)
        return empty, (), 1
    counts = np.empty(len(indptr)-1, dtype=np.int64)
    slot_parts = []
    levels = 1
    # Bound temporary host arrays during case loading; intervals never cross rows.
    for first in range(0, len(indptr)-1, 1024):
        ptr = indptr[first:first+1025]
        rows = np.repeat(np.arange(first, first+len(ptr)-1, dtype=np.int32), np.diff(ptr))
        indices = columns[ptr[0]:ptr[-1]]
        packed_rows, slots, depth = _pack_rows(rows, indices, width)
        counts[first:first+len(ptr)-1] = np.bincount(packed_rows-first, minlength=len(ptr)-1)
        slot_parts.append(slots)
        levels = max(levels, depth)
    ptr = np.r_[0, np.cumsum(counts)]
    slots = np.concatenate((*slot_parts, np.array([-1], dtype=np.int32)))
    # At most twice the compact column count, plus one slot per empty row.
    widths = np.left_shift(1, np.ceil(np.log2(np.maximum(1, counts))).astype(int))
    order, tables = [], []
    for size in np.unique(widths):
        ids = np.flatnonzero(widths == size)
        order.append(ids)
        table = np.empty((len(ids), size), np.int32)
        for start in range(0, len(ids), 1024):
            rows = ids[start:start+1024]
            offset = np.arange(size)
            # Repeat the final interval. An empty row selects the sentinel.
            index = ptr[rows, None] + np.minimum(offset, counts[rows, None]-1)
            table[start:start+len(rows)] = slots[np.where(counts[rows, None], index, -1)]
        tables.append(table)
    inverse = np.argsort(np.concatenate(order)).astype(np.int32)
    return inverse, tuple(tables), levels


def _pack_rows(rows, columns, width):
    row_parts, slot_parts = [], []
    offset = 0
    # Larger intervals have little additional reuse on the nodal graphs.
    for level in range(9):
        paired = np.zeros(len(rows), dtype=bool)
        if level < 8:
            paired[:-1] = ((rows[:-1] == rows[1:]) & (columns[:-1] % 2 == 0)
                           & (columns[1:] == columns[:-1] + 1))
        keep = ~paired
        keep[1:] &= ~paired[:-1]
        row_parts.append(rows[keep])
        slot_parts.append(columns[keep] + offset)
        if not np.any(paired):
            break
        rows, columns = rows[paired], columns[paired] // 2
        offset += width
        width = (width + 1) // 2
    rows = np.concatenate(row_parts)
    order = np.argsort(rows, kind="stable")
    return rows[order], np.concatenate(slot_parts)[order], len(row_parts)


def csr_extrema(u, expanded, rows, columns):
    values = expanded[columns]
    return (u.at[rows].min(values, mode='drop', indices_are_sorted=True),
            u.at[rows].max(values, mode='drop', indices_are_sorted=True))


@partial(jax.custom_jvp, nondiff_argnums=(6,))
def interval_extrema(u, expanded, inverse, tables, ptr, columns, levels):
    """Reduce each field separately so the GPU can fuse the gather and reduction."""
    def reduce_field(field, values):
        lows, highs = [values], [values]
        for _ in range(1, levels):
            lo, hi = lows[-1], highs[-1]
            if len(lo) % 2:
                lo = jnp.concatenate((lo, lo[-1:]))
                hi = jnp.concatenate((hi, hi[-1:]))
            lows.append(jnp.minimum(lo[::2], lo[1::2]))
            highs.append(jnp.maximum(hi[::2], hi[1::2]))
        lo = jnp.concatenate((*lows, jnp.full((1,), jnp.inf, values.dtype)))
        hi = jnp.concatenate((*highs, jnp.full((1,), -jnp.inf, values.dtype)))
        minimum = jnp.concatenate([jnp.min(lo[t], axis=1) for t in tables])
        maximum = jnp.concatenate([jnp.max(hi[t], axis=1) for t in tables])
        return jnp.minimum(field, minimum[inverse]), jnp.maximum(field, maximum[inverse])

    if not tables:
        return u, u
    pairs = [reduce_field(u[:, k], expanded[:, k]) for k in range(u.shape[1])]
    return tuple(jnp.stack(values, axis=1) for values in zip(*pairs))


@interval_extrema.defjvp
def _interval_extrema_jvp(levels, primals, tangents):
    # Use the CSR tie convention, including the owner's contribution. Pass the
    # index arrays through the rule explicitly so grad(jit(...)) can trace them.
    u, expanded, _, _, ptr, columns = primals
    rows = jnp.repeat(jnp.arange(len(u), dtype=ptr.dtype), jnp.diff(ptr),
                      total_repeat_length=len(columns))
    return jax.jvp(lambda x, v: csr_extrema(x, v, rows, columns), (u, expanded), tangents[:2])
