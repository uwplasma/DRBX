"""Continuum-sourced moving-wall six-field MMS; no discrete RHS fit.

Lead time law: rest + (base field-rest)*(1+.2*sin(2*pi*t/.02)).
A*=.01*recorded zero_wall_value_profile with the same factor. Flutter is off because
saved exact jets do not include the transverse geometry derivatives required
for D F, DF G and DF F continuum diffusion.
"""
from ..options import CONDUCTING_WALL, FLOATING_WALL
from typing import NamedTuple
from dataclasses import replace
import jax
import jax.numpy as jnp
from .continuum import source as continuum_source_terms
from ..drb.operator import WallData
from ..drb.wall_traction import surface_admittance
from ..drb.walls import make_wall_data, perpendicular_wall_relations, scalar_wall_load

class ExactJet(NamedTuple):
    """Values n,Te,Ti,Vi,Ve,Omega,phi, logical derivatives, and exact time rates."""
    value: object
    gradient: object
    hessian: object
    dt: object


class Stage(NamedTuple):
    exact:object;rate:object;source:object;wall:object

REST=jnp.array([1.,1.,1.,0.,0.,0.,0.])
PERIOD=.02

def scaled(jets,a,ap,*,nonlinear_phi=False,grounded_phi=False):
    dev=jets.value-REST
    V=REST+a*dev;G=a*jets.gradient;H=a*jets.hessian;dt=ap*dev
    if nonlinear_phi:
        n=V[:,0];gn=G[:,0];hn=H[:,0]
        if grounded_phi:V=V.at[:,6].set(jnp.log(n)+1.71*(V[:,1]-1))
        else:V=V.at[:,6].set(.5*jnp.log(1836/(4*jnp.pi))+jnp.log(n)+1.71*(V[:,1]-1))
        G=G.at[:,6].set(gn/n[:,None]+1.71*G[:,1])
        H=H.at[:,6].set(hn/n[:,None,None]-jnp.einsum('pi,pj->pij',gn,gn)/n[:,None,None]**2+1.71*H[:,1])
        dt=dt.at[:,6].set(dt[:,0]/n+1.71*dt[:,1])
    return ExactJet(V,G,H,dt)

def parallel_continuum(U,ds,dphi,divb,B,tau,mu):
    """JAX port of independent continuum chain rule pkg.references.continuum's independent chain rule."""
    n,t,i,v,e,o=U.T;dn,dt,di,dv,de,do=ds.T
    dj=dn*(v-e)+n*(dv-de)+divb*n*(v-e)
    return jnp.stack([-(dn*e+n*de+divb*n*e),
        -e*dt+2*t/(3*n)*(.71*dj-n*(de+divb*e)),
        -v*di+2*i/(3*n)*(dj-n*(dv+divb*v)),
        -v*dv-(dn*(t+tau*i)+n*(dt+tau*di))/n,
        -e*de-mu*(dn*t+n*dt)/n-.71*mu*dt+mu*dphi,
        -v*do+B*B/n*dj],1)

class StageParameters(NamedTuple):
    rho_star:object;D:object;chi:object;tau:object;mu:object;nu:object;beta_hat:object


class ManufacturedInputs(NamedTuple):
    exact:object;rate:object;source:object
    physical:object;psi:object;wall:WallData;q_flux:object;p_flux:object;hit_state:object


def manufactured_inputs(t,params,data,*,psi_mode):
    amplitude=data.get('amplitude',1.)
    a=amplitude*(1+.2*jnp.sin(2*jnp.pi*t/PERIOD));ap=amplitude*.2*2*jnp.pi/PERIOD*jnp.cos(2*jnp.pi*t/PERIOD)
    nonlinear_potential='uses_nonlinear_manufactured_potential' in data
    grounded='uses_grounded_wall_potential' in data
    nodal=scaled(data['nodal'],a,ap,nonlinear_phi=nonlinear_potential,grounded_phi=grounded)
    V,G,HH,dV=nodal;U=V[:,:6];phi=V[:,6];tau,mu=params.tau,params.mu
    bracket=params.rho_star*continuum_source_terms.point_bracket(data['h'],data['jac'],G[:,6],G[:,:6])
    slots=[0,1,2,5,6];v5,g5,h5=V[:,slots],G[:,slots],HH[:,slots]
    curv=params.rho_star*continuum_source_terms.continuum_curvature_rhs(jnp.moveaxis(v5,-1,0),jnp.moveaxis(g5,-2,0),data['K'],data['B'],tau,psi_mode)
    perp=bracket+jnp.zeros_like(U).at[:,[0,1,2,5]].set(curv)
    perp=perp+params.D*continuum_source_terms.laplacian_cont(data['metric'],data['divA'],data['jac'],G[:,:6],HH[:,:6])
    psi,gpsi,hpsi=continuum_source_terms.psi_derivatives(psi_mode,tau,v5,g5,h5)
    lap_psi=continuum_source_terms.laplacian_cont(data['metric'],data['divA'],data['jac'],gpsi[:,None],hpsi[:,None])[:,0]
    sigma=U[:,5]-params.rho_star**2*lap_psi
    ds=a*data['ds']
    if nonlinear_potential:ds=ds.at[:,6].set(ds[:,0]/U[:,0]+1.71*ds[:,1])
    q=parallel_continuum(U,ds[:,:6],ds[:,6],data['divb'],data['B'],tau,mu)+params.chi[None,:]*a*data['lap']
    current=U[:,0]*(U[:,3]-U[:,4]);local=jnp.zeros_like(U).at[:,4].set(mu*params.nu*current)
    local=local.at[:,1].set(2*params.nu*current**2/(3*U[:,0]))
    A=a*data['A'].value;dA=ap*data['A'].value
    lapA=a*continuum_source_terms.laplacian_cont(data['metric'],data['divA'],data['jac'],data['A'].gradient[:,None],data['A'].hessian[:,None])[:,0]
    ampere_source=-lapA/params.beta_hat-current
    canonical=U.at[:,4].set(U[:,4]-mu*A);rate=dV[:,:6].at[:,4].add(-mu*dA)
    source=rate-(perp+q+local)
    g=REST[:6]+a*(data['g']-REST[:6])
    wall=WallData(polarization_source=sigma,ampere_source=ampere_source)
    return ManufacturedInputs(canonical,rate,source,U,psi,wall,
                              a*data['parallel_wall_flux_base'] if nonlinear_potential else None,
                              a*data['perpendicular_wall_flux_base'] if nonlinear_potential else None,g)


def owner_stage(resolution, data, *, wall_law):
    """Build stage source and strong-wall residuals from owner manufactured field data."""
    grid, plan = resolution.wall_grid, resolution.plan
    q = resolution.q
    mesh = q.mesh
    # Only the prescribed scalar fluxes share one time amplitude. The wall
    # traces and their nonlinear feedback still use the instantaneous state.
    base_load = scalar_wall_load(plan, data["parallel_wall_flux_base"],
                                 plan.chi[1] * data["surface_samples"][:, 7])

    def build(t,plan,data,node_active,base_load):
        params = StageParameters(plan.params.rho_star,plan.params.D,plan.chi,*plan.qparams,plan.nu,plan.beta_hat)
        inputs = manufactured_inputs(t,params,data,psi_mode=plan.opts.psi)
        canonical,rate,source,U,psi,wall,q_flux,p_flux,hit_state = inputs
        w = plan.wall_ops
        tw = w.T@U
        wall = make_wall_data(plan,wall,wall_law=wall_law,z_ext=tw[:,:3])
        pd = perpendicular_wall_relations(U,plan,wall.closure,owner_grid=grid)
        if wall_law == CONDUCTING_WALL:
            flux = p_flux+plan.params.rho_star*jnp.einsum('hij,hj->hi',w.A0plus/w.Js[:,None,None],tw[:,:3]-1.)
            velocity = tw[:,3:5]
        elif wall_law == FLOATING_WALL:
            flux = p_flux
            velocity = tw[:,3:5]-pd['velocity']
        else:
            raise ValueError(wall_law)
        residual = wall.closure.residual._replace(
            q_flux=q_flux, p_psi=(w.T@psi[:,None])[:,0]-pd['psi'],p_omega=tw[:,5],
            p_te=tw[:,1]-1.,p_flux=flux,p_velocity=velocity)
        # Prescribe continuum data at the same physical sites as the wall law.
        a = data.get('amplitude',1.)*(1+.2*jnp.sin(2*jnp.pi*t/PERIOD))
        samples = data['surface_samples']
        n,te,ti,vi,ve,_ = (REST[:6]+a*(samples[:,:6]-REST[:6])).T
        sg = jnp.sign(plan.endpoint['weight'])
        sound = jnp.sqrt(te+plan.params.tau*ti)
        current = n*(vi-ve)
        pressure = 2*(n-1)+(te-1)+(ti-1)
        psi_s = jnp.log(n)+1.71*(te-1)+plan.params.tau*n*ti
        if 'uses_grounded_wall_potential' not in data:
            psi_s += .5*jnp.log(plan.qparams[1]/(4*jnp.pi))
        stress = sg[:,None]*a*samples[:,9:11]*plan.chi[3:5]/jnp.array([1.,plan.qparams[1]])
        force = sg[:,None]*jnp.column_stack((pressure,psi_s-1-pressure-.71*(te-1)))
        force -= jnp.column_stack((stress.sum(1),-stress[:,1]))
        Y = surface_admittance(sg)
        r = residual._replace(
            surface_heat=a*plan.chi[1]*samples[:,7],
            surface_vi=sg*vi-jnp.maximum(sg*vi,sound),surface_current=current,
            surface_law=jnp.column_stack((vi,current))-(Y@force[...,None])[...,0])
        if wall_law == FLOATING_WALL:
            n0,t0,i0,v0,e0,_ = hit_state.T
            signed = plan.q['sg']*v0
            r = r._replace(q_vi=signed-jnp.maximum(signed,jnp.sqrt(t0+plan.params.tau*i0)),
                           q_current=n0*(v0-e0))
        wall = wall._replace(closure=replace(wall.closure,residual=r,scalar_load=a*base_load))
        canonical = jnp.where(node_active[:,None],canonical,REST[:6])
        rate, source = (jnp.where(node_active[:,None],v,0.) for v in (rate,source))
        return Stage(canonical,rate,source,wall)

    execute = jax.jit(build)
    if len(mesh.local_devices)!=mesh.size:
        from ..drb.owner_route_store import replicate
        return lambda t: execute(replicate(mesh,t),plan,data,resolution.node_active,base_load)
    return lambda t: execute(jnp.asarray(t),plan,data,resolution.node_active,base_load)
