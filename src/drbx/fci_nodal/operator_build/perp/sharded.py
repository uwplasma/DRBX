"""Column-parallel metric sampling and SBP setup for a single build mesh."""
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from ...operators.nodal.nodal_layout import eta_planes, wall_points
from ...operators.nodal.sbp_laplacian_plan import (
    _penalty_from_peaks, fourier_half_interp, radial_face_interp, stag_eta, staggered_pair,
)
from .sbp_setup import _rings_per_block


def sample_geometry(options, layout, provider, mesh, memory_budget_bytes):
    reference = provider.reference
    arm = reference.eta_filter_arm
    sampler = arm.build_sampler()
    metric = sampler.metric
    curvature = reference.autodiff()._K_one
    tensor = reference.autodiff_perpendicular()._tensor_one
    axis, = mesh.axis_names
    split = NamedSharding(mesh, P(axis))
    eta = eta_planes(layout)
    modes = arm.spec.max_harmonic_per_period
    nfp, b0 = arm.spec.nfp, reference.B0
    E, width = layout.n_eta, layout.P
    stored = 8 * E * (width * 22 + layout.n * 4)
    # One tile retains one Fourier column and its metrics across all eta planes.
    tile = max(mesh.size, min(256, options.chunk // E))
    if memory_budget_bytes is not None:
        tile = min(tile, (memory_budget_bytes - stored) // (E * 8 * 128))
    tile = tile // mesh.size * mesh.size
    if tile < mesh.size:
        raise MemoryError("Perpendicular geometry requires room for one column on each build device")

    # Every output column stays on its input shard. JAX 0.6.2 checks the
    # replicated identity used inside the batched matrix inverse too strictly.
    @partial(jax.shard_map, mesh=mesh, in_specs=(P(axis), P(axis)), out_specs=P(axis), check_vma=False)
    def nodes(uv, coefficients):
        q = jnp.stack((jnp.repeat(uv[:,0], E), jnp.repeat(uv[:,1], E), jnp.tile(eta,len(uv))), axis=1)
        arg = jnp.asarray(eta)[:, None] * nfp * jnp.arange(1, modes+1)
        flux = coefficients[:, None, 0] + jnp.einsum("em,cmj->cej", jnp.cos(arg), coefficients[:, 1:modes+1])
        flux += jnp.einsum("em,cmj->cej", jnp.sin(arg), coefficients[:, modes+1:])
        m = metric.evaluate(q, reject_nonpositive_J=False)
        Bcontra = flux.reshape(-1, 3) / m.J[:, None] / b0
        B = jnp.maximum(jnp.linalg.norm(jnp.einsum("pij,pj->pi", m.jacobian_matrix, Bcontra),axis=1),1e-30)
        h = jnp.einsum("pij,pj->pi", m.g_cov, Bcontra / B[:,None]) / B[:,None]
        A = jax.vmap(tensor)(q) * jnp.sign(m.J)[:,None,None]
        fields = dict(h=h, jac=jnp.abs(m.J), B=B, A=A, K=jax.vmap(curvature)(q), ginv_u=m.g_contra[:,0],
                      signed=m.J)
        return {key: val.reshape((len(uv), E, *val.shape[1:])) for key, val in fields.items()}
    nodes = jax.jit(nodes)

    columns = np.column_stack((layout.node_u,layout.node_theta))
    padded = ((len(columns) + tile - 1) // tile) * tile
    uv = np.pad(columns, ((0, padded - len(columns)), (0, 0)), mode="edge")
    coefficients = sampler.coefficients(uv, arm.spec)
    blocks = [nodes(jax.device_put(uv[a:a+tile], split), jax.device_put(coefficients[a:a+tile], split))
              for a in range(0, padded, tile)]

    # The periodic eta contractions use every eta plane at a fixed in-plane
    # node. All these samples are local when columns are the distributed axis.
    fields = {key: jnp.concatenate([b[key] for b in blocks], axis=0) for key in blocks[0]}
    signed = fields.pop("signed")
    if not bool(jnp.all(signed > 0) | jnp.all(signed < 0)):
        raise ValueError("The Jacobian changes sign over the nodes")
    if not all(bool(jnp.all(jnp.isfinite(x))) for x in fields.values()) or not bool(jnp.all(fields["B"] > 0)):
        raise ValueError("Nonfinite perpendicular geometry or nonpositive field")

    core, ring = layout.blocks
    nc = core.n_nodes
    u, theta = core.u, core.theta
    c, s = np.cos(theta), np.sin(theta)
    transform = np.zeros((nc,3,3))
    transform[:,0,0], transform[:,0,1] = c, -u*s
    transform[:,1,0], transform[:,1,1], transform[:,2,2] = s, u*c, 1.
    core_tensor = jnp.einsum("nai,neij,nbj->neab", transform, fields["A"][:nc], transform) / u[:,None,None,None]
    xy = core_tensor[:,:,:2,:2]
    peak = jnp.max(jnp.abs(jnp.linalg.eigvalsh(.5*(xy+xy.swapaxes(-1,-2)))))
    Iu = radial_face_interp(ring.m)[[0,-1]]
    Auu = fields["A"][nc:width,:,0,0].reshape(ring.m,ring.N,E)
    ar, aw = np.asarray(jnp.max(jnp.abs(jnp.einsum("km,mne->kne",Iu,Auu)),axis=(1,2)))
    tau, tau_w, _ = _penalty_from_peaks(ar, aw, float(peak), staggered_pair(ring.m).wf[0],
                                         layout.du, core.p, core.R_c)
    inv_u = np.ones(padded)
    inv_u[:nc] = 1./u
    W = np.zeros(padded)
    W[:width] = np.asarray(layout.wxy) * layout.deta
    Ie = jnp.asarray(fourier_half_interp(E, 0.))
    ge2 = jnp.asarray(stag_eta(E, layout.deta)**2)
    aee = (fields["A"][:,:,2,2] * inv_u[:,None]) @ Ie.T
    fields.update(aee_h=aee, ge_diag=(aee * W[:,None]) @ ge2)

    # Redistribute once from complete columns to the physical plane ordering
    # used by the owner layouts. Nondivisible eta counts retain column windows.
    def plane_order(v):
        output = jnp.swapaxes(v, 0, 1)
        if E % mesh.size == 0:
            output = jax.device_put(output, split)
        return output[:, :width]
    fields = {key:plane_order(v) for key,v in fields.items()}
    wp = wall_points(layout,layout.walls[0])
    wr = wp.reshape(-1,3)
    extra = (-len(wr)) % mesh.size
    points = jax.device_put(np.pad(wr,((0,extra),(0,0)),mode="edge"),split)

    @partial(jax.shard_map, mesh=mesh, in_specs=P(axis), out_specs=P(axis), check_vma=False)
    def wall(q):
        m = metric.evaluate(q, reject_nonpositive_J=False)
        return jnp.abs(m.J), m.g_contra[:,0]
    jac, gu = jax.jit(wall)(points)
    if not bool(jnp.all(jnp.isfinite(gu)) & jnp.all(jnp.isfinite(jac))):
        raise ValueError("Nonfinite perpendicular wall geometry")
    fields.update(wall_J=jac[:len(wr)].reshape(wp.shape[:2]), wall_ginv_u=gu[:len(wr)].reshape(wp.shape))
    # The preconditioner chooses its block width from one fully assembled plane.
    first = {k:np.asarray(fields[k][:1]) for k in ("A","jac","ginv_u","aee_h","ge_diag")}
    rings = _rings_per_block(first, layout, tau, tau_w)
    return fields, (float(tau), float(tau_w), rings)
