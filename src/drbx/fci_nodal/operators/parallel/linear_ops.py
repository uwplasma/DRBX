"""Shared JAX linear, M-solve and wall primitives; no application backend."""

import numpy as np
import jax,jax.numpy as jnp

def solve(p,rhs):return p['blocks'](p['H'],rhs)

def gradient(p,x):return solve(p,p['C']@x)

def trace(p,x):return p['R']@x+p['leg'][:,None]*(p['R']@gradient(p,x))

def transpose(p,y):return p['RT']@y+p['CT']@solve(p,p['RT']@(p['leg'][:,None]*y))


@jax.jit
def apply_lift(p,x):
 mu,H=p['mu'],p['H']
 w=mu.reshape((-1,)+(1,)*(np.ndim(x)-1))
 return transpose(p,w*x)/H.reshape((-1,)+(1,)*(np.ndim(x)-1))
