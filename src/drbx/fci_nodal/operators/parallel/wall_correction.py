"""Plane-local wall correction for a single GPU owner."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental.sparse import CSR
import numpy as np
from scipy import sparse
from scipy.linalg import lu_solve


class WallCorrection(NamedTuple):
    transform: jax.Array
    rows: CSR
    transpose_rows: CSR
    ion_inverse: jax.Array | None


def _ion_inverse(lu, pivots, valid):
    """Precompute the floating wall solve only for well-conditioned FP64 blocks."""
    if not jax.config.jax_enable_x64 or lu.dtype != np.float64:
        return None
    inverse = np.zeros_like(lu)
    for i, mask in enumerate(valid):
        size = int(mask.sum())
        if not size:
            continue
        factors = lu[i, :size, :size]
        block = lu_solve((factors, pivots[i, :size]), np.eye(size))
        # Bound ||M||_inf by || |L| |U| ||_inf without reconstructing M.
        # The row permutation leaves this norm unchanged. Keep the LU path
        # if condition amplification alone could reach 1e-13 in FP64.
        u = np.triu(np.abs(factors)).sum(axis=1)
        bound = np.max(u + np.tril(np.abs(factors), -1) @ u)
        condition = bound * np.linalg.norm(block, ord=np.inf)
        if not np.isfinite(condition) or condition * np.finfo(float).eps >= 1e-13:
            return None
        inverse[i, :size, :size] = block
    return inverse


def pack_wall_correction(blocks, trace, signed_flux, coupling, device, *, need_ion=False):
    """Compose R.T diag(signed_flux) R M^-1 on each disjoint mass block.

    Keep C separate, restricted to the active rows in padded solve order.
    A layout with coupling across blocks needs the general wall action.
    """
    ids, lu, pivots, valid, support = blocks
    active = ids[valid]
    if not active.size or len(np.unique(active)) != active.size or not support[active].all():
        return None
    if not support[trace.indices].all():
        return None
    gram = (trace.T @ trace.multiply(signed_flux[:, None])).tocsr()
    transform = np.zeros_like(lu)
    inside = 0
    for i, mask in enumerate(valid):
        rows = ids[i, mask]
        size = len(rows)
        if not size:
            continue
        block = gram[rows][:, rows]
        inside += block.nnz
        factors = lu[i, :size, :size], pivots[i, :size]
        transform[i, :size, :size] = lu_solve(factors, block.toarray().T, trans=1).T
    if inside != gram.nnz:
        return None
    if not np.isfinite(transform).all():
        raise ValueError("Nonfinite wall correction")

    # Insert empty CSR rows at padding positions without copying any nodal row.
    sub = coupling[active]
    counts = np.zeros(ids.size, dtype=np.int32)
    counts[valid.ravel()] = np.diff(sub.indptr)
    ptr = np.empty(ids.size + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(counts, out=ptr[1:])
    rows = sparse.csr_matrix((sub.data, sub.indices, ptr), shape=(ids.size, coupling.shape[1]))

    def place(matrix):
        matrix.sum_duplicates()
        arrays = jax.device_put((matrix.data, matrix.indices, matrix.indptr), device)
        return CSR(arrays, shape=matrix.shape)

    inverse = _ion_inverse(lu, pivots, valid) if need_ion else None
    return WallCorrection(jax.device_put(transform, device), place(rows), place(rows.T.tocsr()),
                          None if inverse is None else jax.device_put(inverse, device))


def _factored_ion(lu, pivots, ion):
    return jax.vmap(jax.scipy.linalg.lu_solve)((lu, pivots), ion)


@jax.custom_jvp
def _apply_inverse(inverse, lu, pivots, ion):
    return inverse @ ion


@_apply_inverse.defjvp
def _apply_inverse_jvp(primals, tangents):
    # Keep the LU primal as well as its derivative in sensitivity runs.
    # A last-bit change in arrival speed can switch the sonic branch.
    return jax.jvp(_factored_ion, primals[1:], tangents[1:])


def forward(p, bulk, x, need_ion):
    """Apply the composed lift. The floating law also needs the true ion gradient."""
    wall = p["wall_correction"]
    ids, lu, pivots, valid = (a[0] for a in p["blocks"].arrays[:4])
    rhs = (wall.rows @ x).reshape(*ids.shape, x.shape[1])

    def lift(values):
        rows = jnp.where(valid, ids, x.shape[0]).ravel()
        out = jnp.zeros((x.shape[0], values.shape[-1]), dtype=values.dtype)
        return out.at[rows].add(values.reshape(ids.size, -1), mode="drop")

    corrected = bulk - lift(wall.transform @ rhs) / p["H"][:, None]
    traces = None
    if need_ion:
        ion = rhs[:, :, 3:4]
        if wall.ion_inverse is None:
            solved = _factored_ion(lu, pivots, ion)
        else:
            solved = _apply_inverse(wall.ion_inverse, lu, pivots, ion)
        trace = p.get("wall_stencils", p["R"])
        traces = trace @ jnp.column_stack((x[:, :4], lift(solved)))
    return corrected, traces


def transpose(p, BT, y):
    wall = p["wall_correction"]
    ids, _, _, valid = (a[0] for a in p["blocks"].arrays[:4])
    scaled = (y / p["H"][:, None])[ids]
    values = wall.transform.swapaxes(-1, -2) @ jnp.where(valid[:, :, None], scaled, 0.)
    return BT @ y - wall.transpose_rows @ values.reshape(ids.size, -1)
