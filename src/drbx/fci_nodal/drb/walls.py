"""Strong P rows and physical wall relations for the conducting and floating wall laws.

All geometry/sparse maps are plan arguments. Residuals and z_ext are independent
data, explicitly stop-gradient.
"""
from ..options import CONDUCTING_WALL, FLOATING_WALL
from dataclasses import dataclass
from typing import NamedTuple
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np
from ..operators.perp.sbp_curvature import _material
from ..operators.perp.sbp_laplacian_apply import _node_derivative
from ..operators.perp.sbp_ops import d_eta,extend_periodic


@dataclass(frozen=True)
class WallOps:
    T:object; TT:object; Tc:object; TcT:object; F:object
    H:object; Om:object; Js:object; curvature_flux:object
    hw:object; bn:object; trace_gram:object; mass_trace_gram:object
    A0plus:object; gi:object; wall_foot_to_hit_area_ratio:object
jax.tree_util.register_dataclass(WallOps,data_fields=list(WallOps.__dataclass_fields__),meta_fields=[])

class Residual(NamedTuple):
    q_flux:object; q_vi:object; q_current:object
    p_psi:object; p_omega:object; p_te:object; p_flux:object; p_velocity:object
    surface_heat:object; surface_vi:object; surface_current:object; surface_law:object

@dataclass(frozen=True)
class Closure:
    residual:Residual; z_ext:object
    wall_law:str='floating_wall'
    scalar_load:object=None
jax.tree_util.register_dataclass(Closure,data_fields=['residual','z_ext','scalar_load'],meta_fields=['wall_law'])


def scalar_wall_load(plan, flux, heat):
    """Lift prescribed density, electron heat and ion heat data into nodal rates."""
    q, port = plan.q, plan.endpoint
    pair = q["RT"] @ ((q["mu"] * q["sg"])[:, None] * flux[:, [0, 2]])
    electron = port["heat_lift"].transpose_apply((port["weight"] * heat)[:, None])
    return jnp.column_stack((pair[:, 0], electron[:, 0], pair[:, 1])) / plan.wall_ops.H[:, None]


def _check_flux_diffusion(chi, q_flux):
    """Reject concrete data that prescribe a scalar flux without its diffusion.

    Traced data are left to the NaN that ``floating_viscous_load`` returns for the same case.
    """
    if isinstance(chi, jax.core.Tracer) or isinstance(q_flux, jax.core.Tracer):
        return
    chi, q_flux = np.asarray(chi)[:3], np.asarray(q_flux)
    for k, name in enumerate(("n", "Te", "Ti")):
        if chi[k] == 0 and np.any(q_flux[:, k] != 0):
            raise ValueError(f"the prescribed {name} wall flux q_flux[:, {k}] is nonzero but chi for {name} is zero; "
                             f"a wall flux needs a positive chi[{k}]")


def make_wall_data(plan,base,*,wall_law,z_ext,residual=None):
    """Prepare the closure and its nodal load together.

    Rebuild with the new residual whenever the prescribed fluxes change.
    """
    nh, nw = len(plan.q['sg']), len(plan.wall_ops.Js)
    if residual is None:
        sites = len(plan.endpoint['weight'])
        residual = Residual(
            jnp.zeros((nh,3)), jnp.zeros(nh), jnp.zeros(nh),
            jnp.zeros(nw), jnp.zeros(nw), jnp.zeros(nw), jnp.zeros((nw,3)), jnp.zeros((nw,2)),
            jnp.zeros(sites), jnp.zeros(sites), jnp.zeros(sites), jnp.zeros((sites,2)),
        )
        load = jnp.zeros((len(plan.wall_ops.H), 3), dtype=plan.wall_ops.H.dtype)
    else:
        _check_flux_diffusion(plan.chi, residual.q_flux)
        load = scalar_wall_load(plan, residual.q_flux, residual.surface_heat)
    closure=Closure(residual,jnp.asarray(z_ext).reshape(nw,3),wall_law,load)
    return base._replace(closure=closure)

def project_mass(w,y,fields):
    result=y
    for f,mask in fields:
        row=w.T@result[:,f:f+1]
        reaction=mask[:,None]*row/w.mass_trace_gram[:,None]
        result=result.at[:,f].add(-(w.TT@reaction)[:,0]/w.H)
    return result


@jax.custom_jvp
def symmetric_positive(A):
    lam,V=jnp.linalg.eigh(A)
    return (V*jnp.maximum(lam,0.)[...,None,:])@jnp.swapaxes(V,-1,-2)
@symmetric_positive.defjvp
def _positive_jvp(primals,tangents):
    A,=primals;dA,=tangents;lam,V=jnp.linalg.eigh(A)
    gap=lam[..., :,None]-lam[...,None,:]
    num=jnp.maximum(lam,0.)[..., :,None]-jnp.maximum(lam,0.)[...,None,:]
    divided=jnp.where(gap!=0,num/jnp.where(gap!=0,gap,1.),(lam[..., :,None]>0).astype(A.dtype))
    vt=jnp.swapaxes(V,-1,-2)
    return symmetric_positive(A),V@(divided*(vt@dA@V))@vt

def material_matrix(z,tau):
    n,t,i=z.T
    rows=[jnp.stack([2*t+2*tau*n*i,2*n,2*tau*n*n],1),
          jnp.stack([4*t/3*(t/n+tau*i),14*t/3,4*tau*n*t/3],1),
          jnp.stack([4*i/3*(t/n+tau*i),4*i/3,4*tau*i/3*(n-2.5)],1)]
    return jnp.stack(rows,1),jnp.stack([t/n+tau*i,3*n/(2*t),3*tau*n*n/(2*i)],1)

def perpendicular_wall_relations(U,plan,closure,*,owner_grid=None):
    w=plan.wall_ops;res=jax.tree.map(jax.lax.stop_gradient,closure.residual)
    zext=jax.lax.stop_gradient(closure.z_ext);tw=w.T@U;z=tw[:,:3];n,t,i=z.T;tau=plan.params.tau
    sound=jnp.sqrt(t+w.gi*tau*i)
    phi=(.5*jnp.log(plan.qparams[1]*t/(2*jnp.pi*(t+w.gi*tau*i)))*t if closure.wall_law==FLOATING_WALL else jnp.zeros_like(t))+res.p_psi
    datum=phi+tau*n*i
    if owner_grid is None:
        E,N=plan.ctx.plan.structure.n_eta,plan.ctx.plan.structure.n
        phi2=phi.reshape(E,N)
        dt=_node_derivative(phi2,1,N).reshape(-1)
        de=d_eta(extend_periodic(phi2,2),plan.ctx.plan.structure.deta,2).reshape(-1)
    else:
        dt,de=_owner_wall_derivatives(w.T.mesh,owner_grid)(phi)
    ven=plan.params.rho_star*(w.hw[:,1]*de-w.hw[:,2]*dt)/w.Js
    A,W=material_matrix(z,tau)
    cn=w.curvature_flux/w.Js
    An=cn[:,None,None]*A-(ven/plan.params.rho_star)[:,None,None]*jnp.eye(3)
    sw=jnp.sqrt(W)
    positive=symmetric_positive(sw[:,:,None]*An/sw[:,None,:])/sw[:,:,None]*sw[:,None,:]
    if closure.wall_law==CONDUCTING_WALL:
        positive=w.A0plus/w.Js[:,None,None]
        mismatch=z-jnp.ones_like(z)
    else:mismatch=z-zext
    flux=res.p_flux-plan.params.rho_star*jnp.einsum('hij,hj->hi',positive,mismatch)
    if closure.wall_law==CONDUCTING_WALL:flux=flux.at[:,1].set(res.p_flux[:,1])
    inward=(ven<0)&(w.bn!=0)
    velocity=jnp.sign(w.bn)[:,None]*sound[:,None]*jnp.ones((1,2))+res.p_velocity
    if closure.wall_law==CONDUCTING_WALL:velocity=res.p_velocity
    return dict(trace=tw,psi=datum,phi=phi,flux=flux,An=An,An_plus=positive,
        sound=sound,ven=ven,inflow=inward,velocity=velocity,z_ext=zext)

def floating_viscous_load(plan,closure,hit_active,traces):
    """Velocity diffusion uses the native traced foot and Dirichlet stiffness."""
    w,p = plan.wall_ops,plan.q
    r = jax.tree.map(jax.lax.stop_gradient,closure.residual)
    ell = jnp.where(hit_active,jnp.abs(p['leg']),1.)
    foot, ion_wall_gradient = traces[:, :4], traces[:, 4]
    arrival = foot[:, 3] + p['leg'] * ion_wall_gradient
    # The prescribed flux fixes the wall gradient q/chi. Zero flux carries no gradient for any
    # chi > 0, and that limit holds at chi = 0. A nonzero flux without diffusion has no gradient,
    # so it gives NaN for the nonfinite state check.
    on = plan.chi[:3] > 0
    shift = (p['sg']*ell)[:,None]*r.q_flux
    shift = jnp.where(on, shift/jnp.where(on, plan.chi[:3], 1.), jnp.where(r.q_flux == 0, 0., jnp.nan))
    thermal = jnp.where(hit_active[:,None],foot[:,:3],1.)+shift
    sound = jnp.sqrt(thermal[:,1]+w.gi*plan.params.tau*thermal[:,2])
    signed = p['sg']*arrival
    vi = p['sg']*(jnp.where(signed>sound,signed,sound)+r.q_vi)
    velocity = jnp.column_stack((vi,vi-r.q_current/thermal[:,0]))
    load = (p['mu']*w.wall_foot_to_hit_area_ratio/ell)[:,None]*velocity
    if "wall_stencils" in p:
        return p["wall_stencils"].transpose_apply(load)
    return p["RT"] @ load


def compatible_state(U,plan,wall):
    """Project initial strong-value rows to supplied constant residual data."""
    w=plan.wall_ops;cl=wall.closure
    result=U
    for f,target,mask in [(5,cl.residual.p_omega,jnp.ones(len(w.Js))),
                          (1,1+cl.residual.p_te,(w.curvature_flux!=0).astype(U.dtype))] if cl.wall_law==CONDUCTING_WALL else [(5,cl.residual.p_omega,jnp.ones(len(w.Js)))]:
        error=(w.T@result[:,f:f+1])[:,0]-jax.lax.stop_gradient(target)
        result=result.at[:,f].add(-(w.TT@((mask*error/w.mass_trace_gram)[:,None]))[:,0]/w.H)
    return result

def moving_rate(y,exact_dt,plan,wall):
    """Hp reaction imposes d(T U)/dt=T dU*/dt on time-dependent strong rows."""
    w=plan.wall_ops;fields=[(5,jnp.ones(len(w.Js)))]
    if wall.closure.wall_law==CONDUCTING_WALL:fields.append((1,(w.curvature_flux!=0).astype(y.dtype)))
    return exact_dt+project_mass(w,y-exact_dt,fields)


@lru_cache(None)
def _owner_wall_derivatives(mesh,grid):
    from jax.sharding import PartitionSpec as P
    from ..operators.perp.owner_plane_layout import exchange_plane_halo

    def local(phi):
        x=phi.reshape(-1,grid.wall_per_plane)
        if min(grid.plane_counts)==max(grid.plane_counts):
            ext=exchange_plane_halo(x,2,'records',mesh.size)
        else:
            count=jnp.asarray(grid.plane_counts)[jax.lax.axis_index('records')]
            last=jax.lax.dynamic_slice_in_dim(x,count-2,2)
            left=jax.lax.ppermute(last,'records',[(p,(p+1)%mesh.size) for p in range(mesh.size)])
            right=jax.lax.ppermute(x[:2],'records',[(p,(p-1)%mesh.size) for p in range(mesh.size)])
            ext=jnp.concatenate((left,x,jnp.zeros_like(right)),axis=0)
            ext=jax.lax.dynamic_update_slice_in_dim(ext,right,count+2,axis=0)
        return (_node_derivative(x,1,grid.wall_per_plane).reshape(-1),
                d_eta(ext,grid.deta,2).reshape(-1))
    return jax.jit(jax.shard_map(local,mesh=mesh,in_specs=P('records'),
                                out_specs=(P('records'),P('records')),check_vma=False))


def perpendicular_wall_rows(U,psi,plan,p_wall,bracket,curvature,energy,B,diffusion_fields):
    """Combine the bracket, curvature, active diffusion columns and wall terms."""
    w=plan.wall_ops;pd=p_wall
    own=w.Tc@U
    velocity=jnp.where(pd['inflow'][:,None],pd['velocity'],own[:,3:5])
    penalty=jnp.maximum(-w.Js*pd['ven'],0.)*(w.bn!=0)
    bracket=bracket.at[:,3:5].add(-w.Om*(w.TcT@(penalty[:,None]*(own[:,3:5]-velocity)))/w.H[:,None])
    q=jnp.column_stack([U[:,0:3],U[:,5],psi-plan.params.tau*U[:,0]*U[:,2]])
    wall_jump=w.curvature_flux[:,None]*(w.T@q-w.Tc@q)
    correction=.5*(w.TT@wall_jump+w.TcT@wall_jump)
    C=curvature+w.Om*correction/w.H[:,None]
    n,t,i=U[:,:3].T
    material=_material(n,t,i,B,plan.params.tau,plan.opts.psi,C[:,:4])
    cpsi=C[:,4]+plan.params.tau*(i*C[:,0]+n*C[:,2])
    out=material+jnp.column_stack([-2*n,-4*t/3,-4*i/3,jnp.zeros_like(n)])*cpsi[:,None]
    fields = plan.opts.curvature_index
    curvature_rhs = plan.params.rho_star * out
    if diffusion_fields:
        diffusion = energy * plan.params.D[jnp.asarray(diffusion_fields)] / w.H[:, None]
        if diffusion_fields == fields:
            # Keep the default MMS update in one scatter.
            curvature_rhs = curvature_rhs - diffusion
        else:
            bracket = bracket.at[:, diffusion_fields].add(-diffusion)
    p = bracket.at[:, fields].add(curvature_rhs)
    p=p.at[:,:3].add(w.Om*(w.TT@(w.Js[:,None]*pd['flux']))/w.H[:,None])
    return p
