"""Moment-preserving quadrature on complete, independently sharded face pairs."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


def group_keys(f, prov, N):
    interface = np.rint(f[:, 4] * N / (2 * np.pi)).astype(np.int64) % N
    return np.column_stack((f[:, :2].astype(np.int64), interface, prov))


def _reduce_group(x, weights, count, degree):
    capacity = (degree + 1) * (degree + 2) // 2
    slots = jnp.arange(capacity)
    valid = jnp.arange(len(weights)) < count
    lower = jnp.min(jnp.where(valid[:, None], x, jnp.inf), axis=0)
    upper = jnp.max(jnp.where(valid[:, None], x, -jnp.inf), axis=0)
    x = (x - (upper + lower) * .5) / jnp.maximum(upper - lower, 1e-15)
    basis = jnp.stack([x[:, 0]**a * x[:, 1]**(d-a)
                       for d in range(degree + 1) for a in range(d + 1)], axis=1)
    total = jnp.sum(jnp.where(valid, weights, 0.))
    normalized = jnp.where(valid, weights / total, 0.)
    bad = jnp.any(valid & ((weights <= 0) | ~jnp.isfinite(weights)))

    def add_site(i, state):
        active, wa, length, invalid = state

        def append(_):
            return active.at[length].set(i), wa.at[length].set(normalized[i]), length + 1, invalid

        def eliminate(_):
            ids = jnp.append(active, i)
            vals = jnp.append(wa, normalized[i])
            null = jnp.linalg.svd(basis[ids].T, full_matrices=True)[2][-1]
            null = jnp.where(jnp.any(null > 0), null, -null)
            positive = null > 0
            ratios = jnp.where(positive, vals / jnp.where(positive, null, 1.), jnp.inf)
            removed = jnp.argmin(ratios)
            diff = (vals - ratios[removed] * null).at[removed].set(0.)
            keep = diff > 0
            # Multiple zero weights may be eliminated at a tie. Preserve insertion
            # order for survivors, including when the next site only appends.
            survivors = jnp.nonzero(keep, size=capacity, fill_value=0)[0]
            length = keep.sum(dtype=jnp.int32)
            return (ids[survivors], jnp.where(slots < length, diff[survivors], 0.), length,
                    invalid | (jnp.min(diff) < -1e-13) | ~jnp.all(jnp.isfinite(diff)))

        return jax.lax.cond(length < capacity, append, eliminate, operand=None)

    initial = (slots.astype(jnp.int32), normalized[:capacity], jnp.int32(capacity), bad)
    ids, wa, length, bad = jax.lax.fori_loop(jnp.int32(capacity), count, add_site, initial)
    ans = jnp.where(slots < length, wa * total, 0.)
    error = jnp.max(jnp.abs(ans @ basis[ids] - jnp.where(valid, weights, 0.) @ basis)) / total
    return ids, ans, length, bad | ~jnp.isfinite(error) | (error > 1e-10)


@lru_cache(maxsize=8)
def _reducer(mesh, degree):
    def solve(xy, w, count):
        return jax.vmap(lambda x, y, n: _reduce_group(x, y, n, degree))(xy, w, count)
    if mesh is not None:
        solve = jax.shard_map(solve, mesh=mesh, in_specs=(P('work'),) * 3,
                              out_specs=(P('work'),) * 4, check_vma=False)
    return jax.jit(solve)


def _cartesian_on_shards(polar, mesh, device):
    """Preserve the Cartesian bits used to choose the canonical cubature sites.

    A one-ulp difference in sin/cos can reverse an SVD null vector and select
    different physical sites. Use the original NumPy conversion separately on
    each bounded CPU shard. Weights and all elimination steps stay on-device.
    """
    placement = NamedSharding(mesh, P('work')) if mesh is not None else device
    polar = jax.device_put(polar, placement)
    pieces = {}
    for shard in polar.addressable_shards:
        coordinates = np.asarray(shard.data[..., :2])
        radius, angle = coordinates[..., 0], coordinates[..., 1]
        xy = np.stack((radius*np.cos(angle), radius*np.sin(angle)),axis=-1)
        pieces[shard.device] = jax.device_put(xy,shard.device)
    if mesh is None:
        return pieces[device], polar[..., 2]
    shape = (*polar.shape[:-1], 2)
    return (jax.make_array_from_single_device_arrays(shape,placement,
                [pieces[d] for d in mesh.devices.flat]), polar[..., 2])


def select(f, keys, ids, degree, *, output_device=None, gather=None, batch_rows=None):
    """Return canonical selected row IDs in ascending order, with positive weights."""
    from ...build_mesh import current_mesh

    capacity = (degree + 1) * (degree + 2) // 2
    if output_device is None:
        output_device = jax.local_devices()[0]
    if not len(ids):
        return np.empty(0, np.int64), jnp.empty(0, jnp.float64, device=output_device), 0
    order = np.lexsort((ids, *keys.T[::-1]))
    boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)) + 1, len(order)]
    sizes = np.diff(boundaries)
    mesh = current_mesh()
    devices = mesh.size if mesh is not None else 1

    if gather is None:
        def gather(at):
            points = jnp.asarray(f)[at]
            return points[:, (2, 3, 10)]

    selected, values = [], []
    short = sizes <= capacity
    if short.any():
        at = order[np.repeat(short, sizes)]
        for first in range(0, len(at), batch_rows or 8192):
            group = at[first:first+(batch_rows or 8192)]
            small = jax.device_put(gather(group)[:len(group),2],output_device)
            if not bool(jnp.all(jnp.isfinite(small) & (small > 0))):
                raise ArithmeticError("Nonpositive source cubature weight")
            selected.append(ids[group])
            values.append(small)
    # Power-of-two size classes keep the number of compilations bounded without
    # splitting a pair. Repeating the last real pair makes padding safe for SVD.
    lengths = 2**np.ceil(np.log2(sizes)).astype(int)
    for width in np.unique(lengths[~short]):
        groups = np.flatnonzero((lengths == width) & ~short)
        batch = devices * max(1, min(64, 4096 // int(width)))
        active = devices
        local_mesh = mesh
        if batch_rows is not None:
            if int(width)>batch_rows:
                raise MemoryError("One complete face pair exceeds its cubature buffer")
            if int(width)*devices>batch_rows:
                active,local_mesh = 1,None
            per_device = int(batch_rows)//(int(width)*active)
            batch = min(batch,active*(1 << (per_device.bit_length()-1)))
        for start in range(0, len(groups), batch):
            g = groups[start:start + batch]
            n = len(g)
            padded = active * (1 << ((n - 1) // active).bit_length())
            g = np.pad(g, (0, padded - n), mode="edge")
            counts = sizes[g].astype(np.int32)
            at = order[boundaries[g, None] + np.minimum(np.arange(width), counts[:, None] - 1)]
            polar = gather(at.ravel())[:at.size].reshape(padded,width,3)
            xy,weight = _cartesian_on_shards(polar,local_mesh,output_device)
            placement = NamedSharding(local_mesh,P('work')) if local_mesh is not None else output_device
            loc, ans, length, bad = _reducer(local_mesh, degree)(xy,weight,jax.device_put(counts,placement))
            loc, length = np.asarray(loc)[:n], np.asarray(length)[:n]
            if np.asarray(bad)[:n].any():
                raise ArithmeticError("Face pair cubature moment/positivity failure")
            keep = np.arange(capacity) < length[:, None]
            selected.append(ids[np.take_along_axis(at[:n], loc, axis=1)[keep]])
            which = jax.device_put(np.flatnonzero(keep),output_device)
            values.append(jnp.take(jax.device_put(ans,output_device).ravel(),which,mode="clip"))
    sel, w = np.concatenate(selected), jnp.concatenate(values)
    perm = np.argsort(sel)
    return sel[perm], jnp.take(w,jax.device_put(perm,output_device),mode="clip"), len(sizes)
