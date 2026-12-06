"""Fixed SBP row factors and mesh-resident metric weights for Neumann energy."""

from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
from scipy import sparse

from ..operators.nodal.sbp_laplacian_assembly import LaplacianAssembly
from ..operators.nodal.sbp_laplacian_plan import fourier_half_interp, LaplacianMetric
from ..operators.perp.sbp_owner import _laplacian_window


@lru_cache(maxsize=2)
def energy_structure(layout, planes):
    """Build factor sparsity once per halo shape, independent of metric values."""
    core, _ = layout.blocks
    cells = (planes, layout.P)
    # Reuse the production SBP plan constructor for its reference derivatives
    # and boundary traces. None of these stencils depends on the physical case.
    identity = np.broadcast_to(np.eye(3), (*cells, 3, 3))
    plan = _laplacian_window(replace(layout, n_eta=planes), LaplacianMetric(identity, np.ones(cells), None),
                             np.ones(cells), 1., 1.)
    asm = LaplacianAssembly(plan, shared=dict(A=plan.A, auu=plan.auu_f, att=plan.att_h, aee=plan.aee_h,
                                              c_core=1., c_wall=1., s_in=1., s_wall=1., Ge_diag=None))
    gu, gt, ge = (x[0] for x in (asm.f_uu, asm.f_tt, asm.f_ee))
    terms = [(gu, 'uu', gu), (gt, 'tt', gt), (ge, 'ee', ge)]
    core_mask = np.tile(np.arange(layout.P) < core.n_nodes, planes)
    for i, j, _ in asm.coll:
        left = sparse.diags(core_mask.astype(float)) @ asm.D[i] if i == j else asm.D[i]
        terms.append((left, ('coll', i, j), asm.D[j]))
    terms.append((asm.shell, 'shell', asm.shell))

    # Expand J.T Om F + F.T Om J into static stencil pairs and dynamic
    # coefficients. J = Tr - Tc, F = (Fc + Fr)/2. Pull the boundary
    # projections into the left factor before inserting each metric diagonal.
    jump = asm.Tr - asm.Tc
    interface = [(jump, 'radial_flux', asm._sel[0] @ gu)]
    ring_jump = asm.Tr.T @ jump
    for j in (1, 2):
        interface.append((ring_jump, ('ring_flux', j), asm.D[j]))
    for i, weights in enumerate((asm._cs, asm._sn)):
        core_jump = asm.Tc.T @ sparse.diags(weights) @ jump
        for j in range(3):
            interface.append((core_jump, ('core_flux', i, j), asm.D[j]))
    terms.extend(interface)
    terms.extend((right, key, left) for left, key, right in interface)
    terms.append((jump, 'penalty', jump))
    return terms, asm.Tw, float(asm.Om[0]), plan.Iu, plan.wf


@lru_cache(maxsize=24)
def _compiled_rows(mesh, fn, distributed, shared):
    axis = P(mesh.axis_names[0])
    specs = (axis,) * distributed + (P(),) * shared
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=specs, out_specs=axis, check_vma=False))


def _map_rows(mesh, fn, *arrays, shared=()):
    """Run a cached local operation on equally sized, possibly padded row shards."""
    width = len(arrays[0])
    pad = -width % mesh.size
    partition = NamedSharding(mesh, P(mesh.axis_names[0]))
    if pad:
        arrays = tuple(jnp.concatenate((x, jnp.broadcast_to(x[-1], (pad, *x.shape[1:])))) for x in arrays)
    kernel = _compiled_rows(mesh, fn, len(arrays), len(shared))
    return kernel(*(jax.device_put(x, partition) for x in arrays),
                  *(jax.device_put(x, NamedSharding(mesh, P())) for x in shared))[:width]


def _to_cartesian(tensor, frame, radius):
    return (frame @ tensor @ frame.swapaxes(-1, -2)) / radius[:, None, None]


def _largest_eigenvalue(tensor):
    return jnp.linalg.eigvalsh(.5 * (tensor + tensor.swapaxes(-1, -2)))[:, -1]


def _interpolate(rows, matrix):
    return rows @ matrix.T


def energy_weights(layout, tensor, aee, tau, measure, interp, wf, mesh):
    """Transform and weight the sampled metric in the frame of each fixed factor."""
    core, ring = layout.blocks
    n, p = tensor.shape[:2]
    nc, m, nth = core.n_nodes, ring.m, ring.N
    rad = np.r_[core.u, np.ones(p-nc)]
    angle = np.r_[core.theta, np.zeros(p-nc)]
    frame = np.broadcast_to(np.eye(3), (p, 3, 3)).copy()
    c, s = np.cos(angle[:nc]), np.sin(angle[:nc])
    frame[:nc, 0, 0], frame[:nc, 0, 1] = c, -core.u*s
    frame[:nc, 1, 0], frame[:nc, 1, 1] = s, core.u*c

    def as_nodes(x):
        return jnp.broadcast_to(x, (n, *x.shape)).reshape((n*p, *x.shape[1:]))

    A = _map_rows(mesh, _to_cartesian, tensor.reshape(n*p, 3, 3), as_nodes(frame), as_nodes(rad)).reshape(n, p, 3, 3)
    xy = A[:, :nc, :2, :2].reshape(n*nc, 2, 2)
    kappa = _map_rows(mesh, _largest_eigenvalue, xy)
    kappa = jnp.pad(kappa.reshape(n,nc), ((0,0),(0,p-nc))) * (core.p/core.R_c)**2
    ring_A = A[:, nc:].reshape(n,m,nth,3,3)
    radial = ring_A[...,0,0].swapaxes(1,2).reshape(n*nth,m)
    auu = _map_rows(mesh, _interpolate, radial, shared=(interp,)).reshape(n,nth,m+1).swapaxes(1,2)
    fourier = fourier_half_interp(nth,layout.delta)
    angular = ring_A[...,1,1].reshape(n*m,nth)
    att = _map_rows(mesh, _interpolate, angular, shared=(fourier,)).reshape(n,m,nth)
    w = layout.wxy * layout.deta
    values = dict(uu=auu*wf[None,:,None]*measure, tt=att*w[nc:].reshape(m,nth),
                  ee=aee*w, shell=kappa*w, radial_flux=.5*measure*auu[:,0],
                  penalty=jnp.full((n,nth), tau*measure))
    for i in range(3):
        for j in range(3):
            if i < 2 or i != j:
                values['coll',i,j] = A[:,:,i,j]*w
            if i < 2:
                values['core_flux',i,j] = (.5*measure*core.R_c) * A[:,:,i,j]
    for j in (1,2):
        values['ring_flux',j] = (.5*measure)*A[:,:,0,j]
    return {key: x.ravel() for key, x in values.items()}
