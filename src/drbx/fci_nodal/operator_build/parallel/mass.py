"""Wall field integrals, observation stencils and complete active solve blocks."""
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import numpy as np

from ...build_mesh import current_mesh, local_prefix
from ...evaluators.magnetic_field import evaluate_frozen_field
from ...evaluators.metric_derivatives import make_function
from .face_projection import _compile, _placed, _power_capacity
from .weights import evaluate_rows


def _area_function(evaluator, layout):
    partials = make_function(evaluator.table, volume_only=True)
    metric, table = evaluator.metric, evaluator.table

    def kernel(wall):
        hits = wall[:, 1:4]
        feet = jnp.stack((jnp.linalg.norm(wall[:, 4:6], axis=1),
                          jnp.arctan2(wall[:, 5], wall[:, 4]) % (2*jnp.pi),
                          (wall[:, 0].astype(jnp.int64)//layout.P+.5)*2*jnp.pi/layout.eta_planes),axis=1)
        delta = feet-hits
        delta = delta.at[:,1:].set((delta[:,1:] + jnp.pi) % (2*jnp.pi) - jnp.pi)

        def periodic(q):
            return q.at[:,1:].set(q[:,1:] % (2*jnp.pi))

        _, hit_A, _, hit = evaluate_frozen_field(metric, table, periodic(hits))
        _, mid_A, _, mid = evaluate_frozen_field(metric, table, periodic(hits+.5*delta))
        d = partials(metric, table.coefficients, periodic(hits+.25*delta))
        exponent = d['divB'] / d['B'][:,2] * .5 * delta[:,2]
        flux = wall[:, 6]
        ratio = flux * hit * jnp.exp(exponent) / mid / flux
        valid = ((jnp.linalg.det(hit_A)>0) & (jnp.linalg.det(mid_A)>0) &
                 (d['J']>0) & (d['M']>0) & (hit>0) & (mid>0) & jnp.isfinite(ratio))
        return ratio, valid

    return _compile(kernel, current_mesh(), 1, 2)


def wall_area(evaluator, layout, wall):
    if not hasattr(evaluator, '_area_ratio'):
        evaluator._area_ratio = _area_function(evaluator,layout)
    mesh = current_mesh()
    size = mesh.size if mesh is not None else 1
    n = len(wall)
    width = size * _power_capacity((n+size-1)//size)
    at = np.pad(np.arange(n), (0,width-n),mode='edge')
    ratio, valid = evaluator._area_ratio(_placed(np.asarray(wall)[at],mesh))
    if not bool(jnp.all(valid)):
        raise ValueError("Invalid frozen field or metric at wall integral")
    return ratio[:n]


@jax.jit
def _wall_moments(values, weight, dirichlet):
    gram = jnp.swapaxes(values, 1, 2) @ (values * weight[...,None])
    moment = jnp.einsum('gij,gi->gj', values, weight)
    stiffness = jnp.swapaxes(values, 1, 2) @ (values * dirichlet[...,None])
    return gram, moment, stiffness, jnp.any(values != 0, axis=1)


@jax.jit
def _factor(mass, gram):
    dense = jnp.diag(mass) - gram
    chol = jnp.linalg.cholesky(dense / jnp.sqrt(mass[:,None] * mass[None,:]),
                               symmetrize_input=False)
    lu, piv = jsl.lu_factor(dense)
    return lu, piv, jnp.all(jnp.isfinite(chol)) & jnp.all(jnp.isfinite(lu))


@partial(jax.jit, donate_argnums=(0, 1, 2, 3))
def _accumulate(gram, stiffness, moment, occupied, ind, g, d, m, touched):
    # Padded group indices point one past the block. Drop those updates,
    # including occupancy, without slicing off the tail of each moment batch.
    pair = ind[:, :, None], ind[:, None, :]
    return (gram.at[pair].add(g, mode="drop"),
            stiffness.at[pair].add(d, mode="drop"),
            moment.at[ind].add(m, mode="drop"),
            occupied.at[ind].max(touched, mode="drop"))


def _block_width(count):
    # Small blocks use powers of two. Bound extra dense work to 31 rows
    # once the block is large enough for factorization cost to matter.
    return _power_capacity(count) if count <= 32 else 32 * ((count + 31) // 32)


def _active_factor(mass, gram, device):
    n = len(mass)
    width = _block_width(n)
    # The inactive diagonal is identity, with no coupling to live rows.
    diagonal = np.ones(width)
    diagonal[:n] = mass
    block = np.zeros((width, width))
    block[:n, :n] = gram
    lu, piv, ok = _factor(jax.device_put(diagonal, device), jax.device_put(block, device))
    if not bool(ok):
        raise np.linalg.LinAlgError("Wall mass block is not positive definite")
    if n < width:
        lu = jax.device_put(np.asarray(lu)[:n, :n].copy(), device)
        piv = local_prefix(piv, n)
    return lu, piv


def wall_factor(table, layout, plane, wall, ratio, h0, budget, retained, *, count=None, values=None):
    """Accumulate within each identical stencil before routing to its solve block."""
    count = len(wall) if count is None else count
    if not count:
        if not bool(jnp.all(jnp.isfinite(h0) & (h0 > 0))):
            raise ArithmeticError("Parallel mass must be finite and positive")
        return h0, None, None
    mesh = current_mesh()
    size = mesh.size if mesh is not None else 1
    devices = mesh.devices.flat if mesh is not None else jax.local_devices()[:1]
    device = devices[plane % size]
    wall = np.asarray(wall)[:count]
    ratio = np.asarray(ratio)
    owners = wall[:,0].astype(np.int64)
    order = np.argsort(owners,kind="stable")
    offset = np.r_[0,np.flatnonzero(np.diff(owners[order]))+1,len(owners)]
    sizes = np.diff(offset)
    keys = table.index[owners[order[offset[:-1]]] % layout.period_nodes]
    local = table.ids[keys]
    valid = np.arange(table.width) < table.ncol[keys,None]
    possible = np.unique(local[valid])
    loc = np.searchsorted(possible, local).astype(np.int32)
    loc[~valid] = 0
    capacity = _block_width(len(possible))
    budget.require(64 * capacity**2, "Wall mass factor", retained=retained)
    gram = jnp.zeros((capacity, capacity), dtype=jnp.float64, device=device)
    stiffness = jnp.zeros_like(gram)
    moment = jnp.zeros(capacity, dtype=jnp.float64, device=device)
    occupied = jnp.zeros(capacity, dtype=bool, device=device)
    widths = np.array([_power_capacity(n) for n in sizes])
    for width in np.unique(widths):
        groups = np.flatnonzero(widths==width)
        batch = max(1,8192//width)
        for start in range(0,len(groups),batch):
            group = groups[start:start+batch]
            count = sizes[group]
            take = order[offset[group,None]+np.minimum(np.arange(width),count[:,None]-1)]
            at = take.ravel()
            if values is None:
                vals,_,_ = evaluate_rows(table,owners[at],wall[at,4:6])
            else:
                vals = values[at]
            vals = np.asarray(vals)[:len(at)].reshape(len(group),width,table.width)
            rows = wall[at].reshape(len(group),width,wall.shape[1])
            padded = size*_power_capacity((len(group)+size-1)//size)
            which = np.pad(np.arange(len(group)),(0,padded-len(group)),mode='edge')
            flux = _placed(rows[which,:,6],mesh)
            length = _placed(rows[which,:,8],mesh)
            scale = _placed(ratio[take[which]],mesh)
            valid_rows = _placed(np.arange(width) < count[which,None],mesh)
            wt = jnp.where(valid_rows,flux*length,0.)
            dc = jnp.where(valid_rows,flux*scale/length,0.)
            g, m, d, touched = _wall_moments(_placed(vals[which],mesh),wt,dc)
            ind = np.full((padded, table.width), capacity, np.int32)
            ind[:len(group)] = loc[group]
            gram, stiffness, moment, occupied = _accumulate(
                gram, stiffness, moment, occupied, jax.device_put(ind, device),
                *jax.device_put((g, d, m, touched), device))
    mass = np.asarray(h0).copy()
    mass[possible] += np.asarray(moment)[:len(possible)]
    if not np.all(np.isfinite(mass) & (mass > 0)):
        raise ArithmeticError("Parallel mass must be finite and positive")
    mass = jax.device_put(mass, device)
    live = np.flatnonzero(np.asarray(occupied)[:len(possible)])
    active = possible[live]
    if not len(active):
        return mass, None, None
    indices = np.ix_(live, live)
    lu, piv = _active_factor(np.asarray(mass)[active], np.asarray(gram)[indices], device)
    return mass, (active, lu, piv), (active, jax.device_put(np.asarray(stiffness)[indices], device))
