"""Preconditioned conjugate gradients."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def _dot(a, b):
    return jnp.sum(a * b)


def _pcg(matvec, b, precond, norm, rtol, maxit, *, dot=_dot, initial=None):
    """Flexible Polak-Ribiere preconditioned CG ``while_loop`` returns ``(x, info)``.

    ``dot``: the inner product (a ``psum`` reduction under ``shard_map``).
    """
    nb0 = norm(b)
    nb = jnp.where(nb0 > 0.0, nb0, 1.0)
    x0 = jnp.zeros_like(b)
    r0, nr = b, nb0
    if initial is not None:
        # A stale guess can be worse than zero, especially for a vanishing
        # right hand side or a tangent solve. Keep the original RHS scale.
        residual = b - matvec(initial)
        size = norm(residual)
        use = size < nb0
        x0 = jnp.where(use, initial, x0)
        r0 = jnp.where(use, residual, b)
        nr = jnp.where(use, size, nb0)

    def cond(st):
        _x, _r, _prev_r, _p, _rz, it, rel = st
        return jnp.logical_and(rel > rtol, it < maxit)

    def body(st):
        # Form a direction only after the stopping test. The final residual
        # never needs a preconditioner application or direction reductions.
        x, r, prev_r, prev_p, prev_rz, it, _rel = st
        z = precond(r)
        rz = dot(r, z)
        beta = jnp.maximum(dot(z, r - prev_r) / prev_rz, 0.0)
        p = z + beta * prev_p
        Ap = matvec(p)
        alpha = rz / dot(p, Ap)
        x = x + alpha * p
        r_new = r - alpha * Ap
        return x, r_new, r, p, rz, it + 1, norm(r_new) / nb

    # Equal initial residuals make the first Polak-Ribiere coefficient zero.
    init = (x0, r0, r0, jnp.zeros_like(r0), jnp.ones_like(nb), jnp.asarray(0), nr / nb)
    x, _r, _prev_r, _p, _rz, it, rel = jax.lax.while_loop(cond, body, init)
    return x, {"iterations": it, "relative_residual": rel, "converged": rel <= rtol}


