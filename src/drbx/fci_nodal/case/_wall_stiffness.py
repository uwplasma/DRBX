"""Add the wall contribution to the parallel velocity stiffness."""

import jax
import jax.numpy as jnp
import numpy as np

from ..operator_build.parallel.row_csr import RowCSR


@jax.jit
def _merge_gram(ptr, col, data, grow, gcol, gram, start, ncols):
    """Coalesce the ordered sparse union on the device owning the output rows."""
    rows = len(ptr) - 1
    r = jnp.searchsorted(ptr[1:], jnp.arange(len(data)), side="right")
    old = r.astype(jnp.int64) * ncols + col
    extra = (grow[:, None] - start).astype(jnp.int64)*ncols + gcol
    keys = jnp.concatenate((old, extra.ravel()))
    values = jnp.concatenate((data, gram.ravel()))
    order = jnp.argsort(keys, stable=True)
    keys, values = keys[order], values[order]
    new = jnp.r_[True, keys[1:] != keys[:-1]]
    group = jnp.cumsum(new) - 1
    sums = jnp.zeros_like(values).at[group].add(values)
    unique = jnp.zeros_like(keys).at[group].set(keys)
    keep = (sums != 0) & (jnp.arange(len(keys)) <= group[-1])
    slots = jnp.nonzero(keep, size=len(keys), fill_value=0)[0]
    pointers = jnp.zeros(rows+1, jnp.int32).at[jnp.where(keep, unique // ncols + 1, rows+1)].add(1, mode="drop")
    return jnp.cumsum(pointers, dtype=jnp.int32), (unique[slots] % ncols).astype(jnp.int32), sums[slots]


def add_dirichlet_grams(neumann, grams, owner_begin, width, budget, retained):
    """Add each active wall Gram to its canonical destination rows exactly once."""
    if not hasattr(neumann, "device_windows"):
        neumann = RowCSR.from_blocks(neumann.shape[1], [neumann])
    blocks = []
    for a, b, ptr, col, data in neumann.device_windows():
        # A reducer window may straddle two launch planes in a custom layout.
        lo = a
        while lo < b:
            plane = (lo + owner_begin) // width
            base = plane*width
            hi = min(b, base+width-owner_begin)
            if lo == a and hi == b:
                pointers, columns, values = ptr, col, data
            else:
                pointers = ptr[lo-a:hi-a+1]
                left, right = int(pointers[0]), int(pointers[-1])
                pointers, columns, values = pointers-left, col[left:right], data[left:right]
            if plane in grams:
                active, gram = grams[plane]
                active = np.asarray(active)
                chosen = np.flatnonzero((active + base >= lo+owner_begin) & (active + base < hi+owner_begin))
                if len(chosen):
                    size = len(values) + len(chosen)*len(active)
                    budget.require(112*size, "Dirichlet sparse row union", retained=retained)
                    device = gram.device if isinstance(gram, jax.Array) else jax.devices()[0]
                    args = (pointers, columns, values, active[chosen]+base, active+base, gram[chosen])
                    pointers, columns, values = _merge_gram(*(jax.device_put(x, device) for x in args),
                                                            lo+owner_begin, neumann.shape[1])
                    count = int(pointers[-1])
                    columns, values = columns[:count], values[:count]
            blocks.append((lo, hi, pointers, columns, values))
            lo = hi
    return RowCSR(neumann.shape, blocks)
