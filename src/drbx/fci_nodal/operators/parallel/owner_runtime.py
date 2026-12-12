"""bounded indexed parallel assembly Q actions on resident owner rows and sparse halo exchanges."""
from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

from . import checked_characteristics as cf
from . import linear_ops as ops, record_runtime as rr
from .status import checked, initial_status, status_add



@lru_cache(None)
def leg_kernel(mesh,tau,mu):
 def rhs(t,st,g,sg):
  d=t-g;ab,valid,codes=cf.action(st,d,jnp,tau,mu)
  v=.5*(-sg[:,None]*jnp.einsum('pij,pj->pi',cf.material(st,jnp,tau,mu),d[:,:5])+ab)
  v=jnp.concatenate([v,(.5*(-sg*st[:,3]+jnp.abs(st[:,3]))*d[:,5])[:,None]],1)
  return v,valid,codes
 return jax.jit(jax.shard_map(rhs,mesh=mesh,in_specs=(P('records'),)*4,
                              out_specs=(P('records'),)*3,check_vma=False))


@lru_cache(None)
def status_kernel(mesh):
 def summarize(valid,codes,states,ids):return rr.reduce_status(status_add(initial_status(),valid,codes,states,ids))
 return jax.jit(jax.shard_map(summarize,mesh=mesh,in_specs=(P('records'),)*4,out_specs=P(),check_vma=False))


def face_weights(ell, mu):
    """Keep the two composed weights in place of the original face geometry."""
    jump = ell**2 / 8
    return dict(jump_weight=jump, deposit_weight=jump * (.5 * mu))


@jax.jit
def face_inputs(L,R,meta,U,bu):
    # Both sets of nodal fields use the same left and right face stencils.
    fields = jnp.concatenate((U, bu), axis=1)
    left, right = L @ fields, R @ fields
    width = U.shape[1]
    state = .5 * (left[:, :width] + right[:, :width])
    state = jnp.where(meta['valid'][:, None], state, jnp.array([1., 1., 1., 0., 0., 0.]))
    jump = meta['jump_weight'][:, None] * (right[:, width:] - left[:, width:])
    return state, jump


@jax.jit
def deposit(L,R,meta,v):
    y = meta['deposit_weight'][:, None] * v
    return R.transpose_apply(y) - L.transpose_apply(y)


class OwnedRuntime:
 def configure(self):
  self.wall_kernel=leg_kernel(self.mesh,*self.params)
  self.summarize=status_kernel(self.mesh)
 def operators(self):
  return {**{k:self.p[k] for k in ['C','CT','G','D','R','RT']},'B':self.B,'BT':self.BT,
          'LN':self.LN,'K_N':self.KN,'K_D':self.KD,'observation_L':self.L,'observation_R':self.R}
 def arrays(self):
  return self.p,self.B,self.BT,self.KN,self.KD,self.L,self.R,self.meta,self.wall_ids
 def _input(self,x,layout,neutral):
  sh=NamedSharding(self.mesh,P('records'))
  if hasattr(x,'sharding') and x.ndim>0 and x.sharding.is_equivalent_to(sh,x.ndim):
   if x.shape[0]!=layout.parts*layout.cap:raise ValueError('Owner input shape differs from the saved layout')
   return x
  return layout.put(x,self.mesh,neutral)
 def node_input(self,x,state=False):
  return self._input(x,self.nodes,[1,1,1,0,0,0] if state else 0)
 def wall_input(self,x,state=True):
  return self._input(x,self.walls,[1,1,1,0,0,0] if state else 0)
 def wall_flux(self,U,g):
  U=self.node_input(U,True);g=self.wall_input(g)
  flux,valid,codes=self.wall_kernel(ops.trace(self.p,U),g,g,self.p['sg'])
  checked(self.summarize(valid,codes,g,self.wall_ids),'wall')
  return flux
 def sat(self,U,g):
  return -ops.apply_lift(self.p,self.wall_flux(U,g))


@lru_cache(None)
def coupled_records(mesh,params,rhs_chunk,*,robust=True):
    from .absolute_flux import absolute_action
    tau,mu=params

    def apply(f,j,ids):
        size=len(f);pad=(-size)%rhs_chunk
        f=jnp.concatenate([f,jnp.broadcast_to(jnp.array([1.,1.,1.,0.,0.,0.]),(pad,6))])
        j=jnp.pad(j,((0,pad),(0,0)));ids=jnp.pad(ids,(0,pad),constant_values=-1)
        def body(carry,z):
            ff,jj,ii=z
            if robust:
                status=carry
                a=absolute_action(ff,jj,tau,mu)
                _,valid,codes,_=cf.spectral(ff,jnp,tau,mu)
                codes=codes|jnp.where(jnp.all(jnp.isfinite(a),axis=1),0,64)
            else:
                status,recovery=carry
                a,valid,codes,failed=cf.action(ff,jj,jnp,tau,mu,robust=False)
                recovery=recovery|jnp.any(failed & (ii>=0))
            v=jnp.concatenate([a,(jnp.abs(ff[:,3])*jj[:,5])[:,None]],1)
            status=status_add(status,(valid&(codes==0))|(ii<0),codes,ff,ii)
            return (status if robust else (status,recovery)),v
        initial=initial_status() if robust else (initial_status(),jnp.asarray(False))
        carry,v=jax.lax.scan(body,initial,(f.reshape(-1,rhs_chunk,6),
                             j.reshape(-1,rhs_chunk,6),ids.reshape(-1,rhs_chunk)))
        values=v.reshape(-1,6)[:size]
        if robust:
            return values,rr.reduce_status(carry)
        status,recovery=carry
        return values,rr.reduce_status(status),jax.lax.pmax(recovery,'records')
    return jax.jit(jax.shard_map(apply,mesh=mesh,in_specs=(P('records'),)*3,
                              out_specs=(P('records'),P()) if robust else (P('records'),P(),P()),
                              check_vma=False))


@lru_cache(None)
def coupled_action(mesh,params,rhs_chunk,*,robust=True):
    """Interior face dissipation for the endpoint material operator."""
    def apply(p,B,BT,L,R,meta,U,mass_ratio,*,corrected=None):
        if corrected is None:
            corrected = rr.bw_action(p, B, U)
        f,j = face_inputs(L,R,meta,U,corrected)
        records = coupled_records(mesh,params,rhs_chunk,robust=robust)(f,j,meta['ids'])
        acc = deposit(L,R,meta,records[0])
        jump = -rr.bw_transpose(p,BT,acc)/p['H'][:,None]
        return (jump.at[:,5].multiply(mass_ratio), *records[1:])
    return jax.jit(apply)
