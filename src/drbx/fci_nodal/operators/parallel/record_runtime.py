"""Shared products, wall corrections and face records on the owner mesh."""

import jax,jax.numpy as jnp
from . import linear_ops as op, wall_correction

def reduce_status(status):
 count,ident,code,state=status;idx=jax.lax.axis_index('records');owner=jax.lax.pmin(jnp.where(count>0,idx,jnp.int32(2147483647)),'records');take=(idx==owner);total=jax.lax.psum(count,'records')
 return total,jnp.where(total>0,jax.lax.psum(jnp.where(take,ident,0),'records'),-1),jax.lax.psum(jnp.where(take,code,0),'records'),jax.lax.psum(jnp.where(take,state,jnp.zeros_like(state)),'records')


def wall_corrected_product(p, bulk, wall_gradient):
    wall_lift = p['RT'] @ ((p['mu'] * p['sg'])[:, None] * wall_gradient)
    return bulk - wall_lift / p['H'][:, None]


def corrected_with_traces(p, bulk, x, *, need_ion):
    """Return the correction and, for floating walls, the four feet and ion gradient."""
    if "wall_correction" in p:
        return wall_correction.forward(p, bulk, x, need_ion)
    gradient = p["R"] @ op.gradient(p, x)
    traces = jnp.column_stack((p["R"] @ x[:, :4], gradient[:, 3])) if need_ion else None
    return wall_corrected_product(p, bulk, gradient), traces


@jax.jit
def bw_action(p, B, x):
    return corrected_with_traces(p, B @ x, x, need_ion=False)[0]


@jax.jit
def bw_transpose(p, BT, y):
    if "wall_correction" in p:
        return wall_correction.transpose(p, BT, y)
    z = y / p["H"][:, None]
    weighted = (p["mu"] * p["sg"])[:, None] * (p["R"] @ z)
    return BT @ y - p["CT"] @ op.solve(p, p["RT"] @ weighted)
