"""One cached JAX path; shared products, wall work and records use one CPU mesh."""

import jax,jax.numpy as jnp
from . import linear_ops as op

def reduce_status(status):
 count,ident,code,state=status;idx=jax.lax.axis_index('records');owner=jax.lax.pmin(jnp.where(count>0,idx,jnp.int32(2147483647)),'records');take=(idx==owner);total=jax.lax.psum(count,'records')
 return total,jnp.where(total>0,jax.lax.psum(jnp.where(take,ident,0),'records'),-1),jax.lax.psum(jnp.where(take,code,0),'records'),jax.lax.psum(jnp.where(take,state,jnp.zeros_like(state)),'records')


def wall_corrected_product(p, bulk, wall_gradient):
    wall_lift = p['RT'] @ ((p['mu'] * p['sg'])[:, None] * wall_gradient)
    return bulk - wall_lift / p['H'][:, None]


@jax.jit
def bw_action(p, B, x):
    return wall_corrected_product(p, B @ x, p['R'] @ op.gradient(p, x))


@jax.jit
def bw_transpose(p,BT,y):
 z=y/p['H'][:,None]
 return BT@y-p['CT']@op.solve(p,p['RT']@((p['mu']*p['sg'])[:,None]*(p['R']@z)))
