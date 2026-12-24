"""Device-resident strong-wall parallel and perpendicular evaluation and nonautonomous SSPRK3."""
from ..options import CONDUCTING_WALL, DEFAULT_AMPERE_PRECONDITIONER
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from ..operators.perp import sbp_owner as sbp
from ..operators.perp.sbp_boundary import SatBoundaryData
from ..operators.perp.sbp_curvature import curvature_flux
from ..operators.parallel.record_runtime import corrected_with_traces
from ..operators.parallel.owner_runtime import coupled_action
from . import afc, endpoint, walls
from .owner_load import perpendicular_partition_specs
from .stepper import ssprk3_step, stage_value


def _wall_trace(field, weights, nodes_per_ring):
    # Each angular wall node traces the four outer radial rings on its plane.
    outer = field[:, -4 * nodes_per_ring:].reshape(field.shape[0], 4, nodes_per_ring)
    return jnp.sum(weights[None, :, None] * outer, axis=1)


def _wall_lift(rows, gram, weights, shape, nodes_per_ring, slabs):
    scaled = rows.reshape(-1, nodes_per_ring) / gram.reshape(-1, nodes_per_ring)
    outer = scaled[:, None, :] * weights[None, :, None]
    lifted = jnp.pad(outer.reshape(shape[0], -1), ((0, 0), (shape[1] - 4 * nodes_per_ring, 0)))
    return sbp._mask_owned(lifted, slabs)


def _stage_ok(aux):
    """Combine the replicated face and solve decisions inside the RHS executable."""
    valid = (aux["invalid_records"] == 0) & aux["polarization"]["converged"]
    if "ampere" in aux:
        valid = valid & aux["ampere"]["converged"]
    if "needs_root_recovery" in aux:
        valid = valid & jnp.logical_not(aux["needs_root_recovery"])
    return valid


def state_valid(u):
    return jnp.all(jnp.isfinite(u)) & jnp.all(u[:, :3] > 0)


def _projected_update(index, initial, current, tendency, h, plan, wall):
    raw = stage_value(index, initial, current, tendency, h)
    projected = walls.compatible_state(raw, plan, wall)
    return projected, state_valid(projected)


def _diffusion_fields(D):
    """Choose the static Laplacian columns once when constructing the owner actions."""
    if isinstance(D, jax.core.Tracer):
        # A coefficient differentiated at zero still has a nonzero tangent.
        return tuple(range(D.shape[0]))
    # D is replicated, so each process needs only its local copy.
    local = D.addressable_data(0) if isinstance(D, jax.Array) else D
    return tuple(np.flatnonzero(np.asarray(local)).tolist())


def _diffusion_energy(u, positive, fields):
    if not fields:
        return None
    return positive(u[..., fields]).reshape(-1, len(fields))


def owner_actions(resolution, *, switches, face_record_chunk=None, optimistic_recovery=False,
                  ampere_rtol=None, ampere_preconditioner=DEFAULT_AMPERE_PRECONDITIONER,
                  stage_status_only=False):
    """Compile raw/forced evaluation and stage projection on the shared owner mesh.

    The forced action accepts the previous stage potentials (A, psi) as guesses.
    Construct new actions when changing which perpendicular coefficients are zero.

    ``ampere_rtol`` replaces the perpendicular solve tolerance for the Ampère solve; ``ampere_preconditioner``
    is ``"shifted"`` (plane factors of the shifted operator) or ``"plane"`` (those of the Laplacian).
    """
    switches.require_implemented()
    if switches.flutter != 'off':
        raise NotImplementedError('The owner evaluator requires flutter off under the scheme lock')
    plan, q, slabs = resolution.plan, resolution.q, resolution.slabs
    if ampere_preconditioner == "shifted" and plan.ctx.shifted is None:
        raise ValueError('ampere_preconditioner="shifted" needs a resolution loaded with ampere_preconditioner="shifted"')
    mesh, grid, opts = q.mesh, resolution.wall_grid, plan.opts
    diffusion_fields = _diffusion_fields(plan.params.D)
    sh = P(sbp.AXIS)
    spec = perpendicular_partition_specs(plan.ctx)
    shape = (slabs.capacity, plan.ctx.nodal.structure.P)
    N = grid.wall_per_plane
    tau, mu = q.params
    chunk = q.rhs_chunk if face_record_chunk is None else face_record_chunk
    q_action = coupled_action(mesh,q.params,chunk,robust=not optimistic_recovery)

    def unpack(ctx):
        return jax.tree.map(lambda a,s:a[0] if s else a,ctx,spec)

    def ampere(ctx,U,source,beta,guess):
        ctx = unpack(ctx)
        u = U.reshape(*shape,6)
        return sbp.ampere_owner(
            ctx.laplacian,ctx.shifted if ampere_preconditioner=="shifted" else ctx.factors,slabs,
            u[...,0],u[...,3],u[...,4],beta=beta,mu=mu,
            rtol=opts.phi_rtol if ampere_rtol is None else ampere_rtol,maxit=opts.phi_maxit,
            initial=None if guess is None else guess.reshape(shape),
            c_kappa=opts.laplacian_c_kappa,source=None if source is None else source.reshape(shape))

    def ampere_flat(ctx,U,source,beta,guess):
        A,j,ve,info = ampere(ctx,U,source,beta,guess)
        return A.ravel(),j.ravel(),ve.ravel(),info

    ampere_map = jax.shard_map(ampere_flat,mesh=mesh,in_specs=(spec,sh,sh,P(),sh),
                              out_specs=(sh,sh,sh,P()),check_vma=False)

    def p_stage(ctx,U,datum,gram,H,sigma,own,guess,rho):
        ctx = unpack(ctx)
        u = U.reshape(*shape,6)
        coeff = ctx.laplacian.t_out[-4:]
        def lift(x):
            return _wall_lift(x, gram, coeff, shape, N, slabs)
        def project(x):
            return x - lift(_wall_trace(x, coeff, N))
        def positive(x):
            # Polarization and diffusion use the same homogeneous conormal energy.
            # Strong traces and prescribed wall fluxes are applied separately.
            return sbp.laplacian_owner(ctx.laplacian, x, slabs, kinds="neumann",
                                       c_kappa=opts.laplacian_c_kappa, positive=True)
        psi,info = sbp.strong_psi_owner(u[...,5],H.reshape(shape),datum,
            None if sigma is None else sigma.reshape(shape),ctx.factors,slabs,
            rho_star=rho,rtol=opts.phi_rtol,maxit=opts.phi_maxit,positive=positive,project=project,lift=lift,
            initial=None if guess is None else guess.reshape(shape))
        phi = psi-tau*u[...,0]*u[...,2]
        br = rho*sbp.sbp_bracket_owner(ctx.nodal,phi,u,SatBoundaryData((own.reshape(-1,N,6),)),
                                      1.,slabs,opts.bracket_c_kappa)
        fields = jnp.concatenate((u[...,:3],u[...,5:6],phi[...,None]),axis=-1)
        curv = sbp.curvature_derivative_owner(ctx.nodal,curvature_flux(ctx.nodal),fields,slabs)
        energy = _diffusion_energy(u, positive, diffusion_fields)
        return (psi.ravel(), br.reshape(-1, 6), curv.reshape(-1, 5),
                energy, ctx.nodal.B.ravel(), info)

    p_map = jax.shard_map(p_stage,mesh=mesh,in_specs=(spec,)+(sh,)*7+(P(),),
                         out_specs=(sh,sh,sh,sh if diffusion_fields else None,sh,P()),check_vma=False)

    def evaluate(U,plan,q_arrays,wall,node_active,hit_active,guesses):
        cl = wall.closure
        if cl is None or switches.wall!=cl.wall_law:
            raise ValueError('The owner operator needs the selected strong-wall closure')
        a0, psi0 = guesses
        aux = {}
        if switches.em == 'on':
            A,j,ve,info = ampere_map(plan.ctx,U,wall.ampere_source,plan.beta_hat,a0)
            physical = U.at[:,4].set(ve)
            aux = dict(A=A,current=j,ampere=info)
        else:
            physical = U
        w = plan.wall_ops
        pd = walls.perpendicular_wall_relations(physical,plan,cl,owner_grid=grid)
        own = w.Tc @ physical
        psi,br,curv,energy,B,pol = p_map(plan.ctx,physical,pd['psi'],w.trace_gram,w.H,
                wall.polarization_source,own,psi0,plan.params.rho_star)
        p = walls.perpendicular_wall_rows(physical,psi,plan,pd,br,curv,energy,B,diffusion_fields)
        data,Bmap,BT,KN,KD,L,R,meta = q_arrays
        hp = w.H
        hit,jwall = endpoint.wall_state(plan,physical,psi,cl)
        parallel = endpoint.transport(plan.endpoint,physical,hit,jwall,psi,hp,data['B2'],tau,mu)
        stiffness = KN @ physical
        corrected, traces = corrected_with_traces(
            data, stiffness * Bmap.left[:, None], physical, need_ion=cl.wall_law != CONDUCTING_WALL)
        faces = q_action(data,Bmap,BT,L,R,meta,physical,plan.mass_ratio,corrected=corrected)
        parallel += faces[0]
        status = faces[1]
        if optimistic_recovery:
            aux['needs_root_recovery'] = faces[2]
        if cl.wall_law == CONDUCTING_WALL:
            viscous_load = plan.endpoint["traction"].transpose_apply(hit[:,3:5])
        else:
            viscous_load = walls.floating_viscous_load(plan,cl,hit_active,traces)
        other = jnp.array([0,2])
        # The face correction already computed the common product on physical Vi, Ve and Te.
        heat = None
        if "velocity_delta" in data:
            visc = stiffness[:,3:5] + data["velocity_delta"] @ physical[:,3:5]
            heat = stiffness[:,1:2] + data["heat_delta"] @ physical[:,1:2]
        else:
            visc = KD @ physical[:,3:5]
        scalar, aux['limiter'] = afc.scalar_diffusion(
            plan.afc, plan.electron_afc, physical, plan.chi, hp, common_stiffness=stiffness[:, other],
            heat_stiffness=heat, shared_edges=plan.shared_edges)
        load = cl.scalar_load
        if load is None:
            load = walls.scalar_wall_load(plan, cl.residual.q_flux, cl.residual.surface_heat)
        scalar = scalar + jax.lax.stop_gradient(load)
        velocity = (viscous_load-visc)*plan.chi[3:5]/data['dirichlet_mass'][:,None]
        vorticity = -stiffness[:,5:6]*plan.chi[5]/hp[:,None]
        parallel += jnp.column_stack((scalar,velocity,vorticity))
        aux['wall_flux'] = jnp.sum(plan.endpoint['weight']*hit[:,0]*hit[:,3])
        aux['wall_current'] = jnp.sum(plan.endpoint['weight']*jwall)
        current = physical[:,0]*(physical[:,3]-physical[:,4])
        local = jnp.zeros_like(U).at[:,4].set(mu*plan.nu*current)
        local = local.at[:,1].set(2*plan.nu*current**2/(3*physical[:,0]))
        hard = [(5,jnp.ones_like(w.Js))]
        if cl.wall_law == CONDUCTING_WALL:
            hard.append((1,(w.curvature_flux!=0).astype(U.dtype)))
        value = walls.project_mass(w,p+parallel+local,hard)
        aux.update(psi=psi, polarization=pol, records=status, invalid_records=status[0])
        aux["stage_ok"] = _stage_ok(aux)
        return jnp.where(node_active[:,None],value,0), aux

    def forced(U,plan,q_arrays,stage,node_active,hit_active,guesses):
        raw,aux = evaluate(U,plan,q_arrays,stage.wall,node_active,hit_active,guesses)
        if stage_status_only:
            # Select outputs inside the JIT so unused reporting reductions can be eliminated.
            aux = {key: aux[key] for key in
                   ("A", "psi", "stage_ok", "invalid_records", "ampere", "polarization", "needs_root_recovery") if key in aux}
        return walls.moving_rate(raw+stage.source,stage.rate,plan,stage.wall),aux

    raw_ex, force_ex = jax.jit(evaluate), jax.jit(forced)
    update_ex = jax.jit(_projected_update, static_argnums=0)
    args = (plan,q.arrays()[:-1])
    active = (resolution.node_active,resolution.hit_active)

    def raw(U,wall):
        return raw_ex(U,*args,wall,*active,(None,None))

    def force(U,stage,guesses=(None,None),*,plan=plan):
        return force_ex(U,plan,args[1],stage,*active,guesses)

    def update(index, initial, current, tendency, h, stage):
        return update_ex(index, initial, current, tendency, h, plan, stage.wall)

    return raw, force, update


def owner_timestep(resolution):
    """Locked global step size from the n/Te/Ti positivity bounds and the Vi/Ve diffusion bound.

    Vi/Ve parallel diffusion is m dV/dt = -chi K_D V + load with K_D symmetric positive semidefinite,
    so m^-1 K_D is self-adjoint in the m-weighted norm, with eigenvalues in [0, r] where
    r = max_i sum_j |K_D[i,j]| / m_i (Gershgorin). Forward Euler then contracts that norm for
    dt * chi * r <= 2, and so does SSPRK3, a convex mix of forward Euler steps. Short wall legs
    put a large mu/ell on the diagonal of a small cut-row mass and set this bound.
    """
    p = resolution.plan
    bound = afc.owner_positivity_bound(p.afc,p.wall_ops.H,p.chi)
    heat = afc.owner_positivity_bound(p.electron_afc,p.wall_ops.H,p.chi)
    bounds = bound['bounds_n_Te_Ti'].at[1].set(heat['bounds_n_Te_Ti'][1])
    rate = jnp.max(p.q['dirichlet_row_abs_sum']/p.q['dirichlet_mass'])
    velocity = 2/(rate*jnp.asarray(p.chi)[3:5])
    minimum = jnp.minimum(jnp.min(bounds),jnp.min(velocity))
    bound = dict(bound,bounds_n_Te_Ti=bounds,bounds_Vi_Ve=velocity,minimum=minimum,
                 electron_low_diagonal_over_Hp_max=heat['low_diagonal_over_Hp_max'],
                 dirichlet_row_sum_over_mass_max=rate)
    return bound,.9*minimum


def owner_step(rhs,U,t,h,*,prepare,update,observe,m0):
    """Advance an already validated owner state and observe each newly projected state."""
    def checked(*args):
        state, valid = update(*args)
        observe(valid)
        return state
    return ssprk3_step(rhs, U, t, h, prepare=prepare, update=checked, m0=m0)
