"""Neighbourhood extrema over disjoint power-of-two intervals of CSR columns."""
import jax
import jax.numpy as jnp
import numpy as np


def interval_indices(indptr, columns, width):
    """Cover each row exactly. Adjacent siblings are replaced by their parent."""
    if len(indptr) < 2:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, 1
    row_parts, slot_parts = [], []
    levels = 1
    # Bound temporary host arrays during case loading; intervals never cross rows.
    for first in range(0, len(indptr)-1, 1024):
        ptr = indptr[first:first+1025]
        rows = np.repeat(np.arange(first, first+len(ptr)-1, dtype=np.int32), np.diff(ptr))
        indices = columns[ptr[0]:ptr[-1]]
        packed_rows, slots, depth = _pack_rows(rows, indices, width)
        row_parts.append(packed_rows)
        slot_parts.append(slots)
        levels = max(levels, depth)
    return np.concatenate(row_parts), np.concatenate(slot_parts), levels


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


def interval_extrema(u, expanded, rows, slots, ptr, columns, levels):
    # Use the original CSR derivative at tied extrema. A tree of pairwise minima
    # has the same values but can distribute a tangent differently at a tie.
    @jax.custom_jvp
    def extrema(u, expanded):
        lows, highs = [expanded], [expanded]
        for _ in range(1, levels):
            lo, hi = lows[-1], highs[-1]
            if len(lo) % 2:
                lo = jnp.concatenate((lo, lo[-1:]))
                hi = jnp.concatenate((hi, hi[-1:]))
            lows.append(jnp.minimum(lo[::2], lo[1::2]))
            highs.append(jnp.maximum(hi[::2], hi[1::2]))
        return (u.at[rows].min(jnp.concatenate(lows)[slots], indices_are_sorted=True),
                u.at[rows].max(jnp.concatenate(highs)[slots], indices_are_sorted=True))

    @extrema.defjvp
    def extrema_jvp(primals, tangents):
        original = jnp.repeat(jnp.arange(len(u), dtype=ptr.dtype), jnp.diff(ptr),
                              total_repeat_length=len(columns))
        return jax.jvp(lambda x, v: csr_extrema(x, v, original, columns), primals, tangents)

    return extrema(u, expanded)
