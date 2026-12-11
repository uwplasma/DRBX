"""Endpoint wall fluxes and the perpendicular-mass gradient/divergence pair."""
import jax
import jax.numpy as jnp

from ..options import FLOATING_WALL
from .wall_traction import surface_admittance


def wall_state(plan, U, psi, closure):
    port = plan.endpoint
    # Signed magnetic surface measure is also zero on padded owner rows.
    w = port["weight"]
    active = w != 0
    sg = jnp.sign(w)
    trace = jnp.where(active[:,None],port["trace"]@U,jnp.array([1.,1.,1.,0.,0.,0.]))
    n,te,ti,vi,_,omega = trace.T
    data = jax.tree.map(jax.lax.stop_gradient,closure.residual)
    if closure.wall_law == FLOATING_WALL:
        sound = jnp.sqrt(te+plan.params.tau*ti)
        vi = sg*(jnp.where(sg*vi>sound,sg*vi,sound)+data.surface_vi)
        current = data.surface_current
    else:
        aw = port["traction_weight"]
        # Eliminate the two viscous tractions in the conducting-wall law.
        foot = (port["traction"]@U[:,3:5])/jnp.where(aw>0,aw,1.)[:,None]
        k = aw/jnp.where(active,abs(w),1.)
        ci,ce = plan.chi[3]*k,plan.chi[4]*k/plan.qparams[1]
        pressure = 2*(n-1)+te-1+ti-1
        potential = (port["trace"]@psi[:,None])[:,0]
        effort = sg[:,None]*jnp.column_stack((pressure,potential-1-pressure-.71*(te-1)))
        load = effort+jnp.column_stack((ci*foot[:,0]+ce*foot[:,1],-ce*foot[:,1]))
        drag = jnp.stack((jnp.column_stack((ci+ce,-ce/n)),jnp.column_stack((-ce,ce/n))),axis=1)
        Y = surface_admittance(sg)
        v = jnp.linalg.solve(jnp.eye(2)+Y@drag,(Y@load[...,None])+data.surface_law[...,None])[...,0]
        vi,current = v.T
    return jnp.column_stack((n,te,ti,vi,vi-current/n,omega)), current


def transport(port, U, hit, current, psi, hp, B2, tau, mu):
    """Apply both sides of discrete integration by parts with the same wall flux."""
    n,te,ti,vi,ve,omega = U.T
    nh,th,ih,vih,veh,oh = hit.T
    fe,fi = n*ve,n*vi
    eh,fh = nh*veh,nh*vih
    pe,pi = n*te,n*ti
    cols = jnp.column_stack
    gradient = port["gradient"]
    grad = (gradient@cols((pe+tau*pi,pe,te,pi,vi,ve,psi,omega)))/hp[:,None]
    volume_flux = cols((fe,fi,vi,ve,pe*ve,pi*vi,fi*vi,fe*ve,vi*omega,n*(vi-ve)))
    wall_flux = cols((eh,fh,vih,veh,eh*th,fh*ih,fh*vih,eh*veh,vih*oh,current))
    div = (port["trace"].transpose_apply(port["weight"][:,None]*wall_flux)
           -gradient.transpose_apply(volume_flux))/hp[:,None]
    dfe,dfi,dvi,dve,dpet,dpit,dmomi,dmome,dvo,dcurrent = div.T
    dj = dfi-dfe
    dn = -dfe
    dpe = -dpet+(2/3)*(.71*te*dj-pe*dve)
    dpi = -dpit+(5/3)*ti*dj-(2/3)*pi*dvi
    ai = -(dmomi+fi*grad[:,4]-vi*dfi)/(2*n)-grad[:,0]/n
    ae = -(dmome+fe*grad[:,5]-ve*dfe)/(2*n)-mu*(grad[:,1]/n+.71*grad[:,2]+tau*grad[:,3]-grad[:,6])
    om = -.5*(vi*grad[:,7]+dvo-omega*dvi)+B2*dcurrent/n
    return cols((dn,(dpe-te*dn)/n,(dpi-ti*dn)/n,ai,ae,om))
