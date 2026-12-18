"""Add the wall contribution to the parallel velocity stiffness."""

import jax
import numpy as np

from ..operator_build.parallel.face_projection import _power_capacity, _sum_parts
from ..operator_build.parallel.row_csr import RowCSR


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
                pointers = np.asarray(ptr)[lo-a:hi-a+1]
                left, right = int(pointers[0]), int(pointers[-1])
                pointers, columns, values = pointers-left, np.asarray(col)[left:right], np.asarray(data)[left:right]
            if plane in grams:
                active, gram = grams[plane]
                active = np.asarray(active)
                chosen = np.flatnonzero((active + base >= lo+owner_begin) & (active + base < hi+owner_begin))
                if len(chosen):
                    size = len(values) + len(chosen)*len(active)
                    budget.require(112*_power_capacity(size), "Dirichlet sparse row union", retained=retained)
                    device = gram.device if isinstance(gram, jax.Array) else jax.devices()[0]
                    # Route this plane's active rows into the same bounded
                    # coalescing kernel as ordinary sparse face windows.
                    counts = np.zeros(hi-lo+1, np.int32)
                    counts[active[chosen] + base - lo - owner_begin + 1] = len(active)
                    extra = (np.cumsum(counts, dtype=np.int32),
                             np.tile(active+base, len(chosen)), np.asarray(gram)[chosen].ravel())
                    pointers, columns, values = _sum_parts(
                        [(pointers, columns, values), extra], hi-lo, device)
            blocks.append((lo, hi, pointers, columns, values))
            lo = hi
    return RowCSR(neumann.shape, blocks)
