"""Merge short wall pieces beside their owner, then restore canonical row order."""

import jax
import jax.numpy as jnp
import numpy as np

from ...geometry_build.indexed import RowBlocks
from ._rays import merge_extrema


@jax.jit
def _targets(rows, side, ids, hop, rings, fraction):
    owner = rows[:,0].astype(jnp.int64)
    ring = rings[owner % len(rings)]
    short = (rows[:,9] == 0) & (rows[:,8] < fraction * hop[ring])
    key = (2 * owner + (side + 1) // 2)*2 + (rows[:,9] != 0)
    order = jnp.lexsort((ids, key))
    keys = key[order]
    starts = jnp.searchsorted(keys, keys, side='left')
    ends = jnp.searchsorted(keys, keys, side='right')
    feet = rows[order,4:6]
    eligible = (rows[order,9] == 0) & ~short[order]

    def target(i):
        def nearest():
            def compare(j, state):
                best, best_id = state
                delta = feet[j] - feet[i]
                distance = jnp.dot(delta,delta)
                take = eligible[j] & (distance < best)
                return jnp.where(take,distance,best), jnp.where(take,order[j],best_id)
            _, dest = jax.lax.fori_loop(starts[i], ends[i], compare,
                                        (jnp.float64(jnp.inf),order[starts[i]]))
            return dest
        return jax.lax.cond(short[order[i]], nearest, lambda: order[i])

    return jnp.zeros_like(order).at[order].set(jax.lax.map(target,jnp.arange(len(rows))))


@jax.jit
def _combine(rows, flux, targets, ids, flags):
    # The original merge accumulates weights in canonical source-row order.
    order = jnp.argsort(ids)
    counts = jnp.zeros(len(rows), jnp.int64).at[targets].add(1)
    marked = jnp.zeros(len(rows), bool).at[targets].max(flags)

    def accumulate_flux(j, sums):
        i = order[j]
        return sums.at[targets[i]].add(flux[i])

    sums = jax.lax.fori_loop(0,len(rows),accumulate_flux,jnp.zeros_like(flux))
    weights = flux / sums[targets]
    ref = rows[targets,2:4]
    angles = ref + (rows[:,2:4]-ref+jnp.pi) % (2*jnp.pi) - jnp.pi
    fields = jnp.column_stack((angles,rows[:,4:6],rows[:,8]))
    def accumulate(j, values):
        i = order[j]
        return values.at[targets[i]].add(weights[i]*fields[i])

    values = jax.lax.fori_loop(0,len(rows),accumulate,jnp.zeros_like(fields))
    changed = counts > 1
    merged = rows.at[:,1].set(1.).at[:,2:4].set(values[:,:2] % (2*jnp.pi))
    merged = merged.at[:,4:6].set(values[:,2:4]).at[:,8].set(values[:,4])
    return jnp.where(changed[:,None],merged,rows), sums, counts, marked


def _ring_hops(faces, rings, needed):
    # All symmetry copies share path length. The median of the source sample
    # equals the median of those same values repeated for each field period.
    lengths = {}
    for r in needed:
        chunks = []
        for block in faces.blocks:
            ring = jax.device_put(rings,block.device)
            include = jnp.any(ring[block[:,:2].astype(jnp.int64) % len(ring)] == r,axis=1)
            count = int(include.sum())
            if count:
                ix = jnp.nonzero(include,size=count)[0]
                chunks.append(block[ix,9])
        if not chunks:
            raise ValueError(f'Wall ring {r} has no incident face')
        dest = faces.blocks[int(r) % len(faces.blocks)].device
        lengths[int(r)] = float(jnp.median(jnp.concatenate([jax.device_put(v,dest) for v in chunks])))
    return lengths


def bind(context):
    n = context.N
    arrays = context.out / 'arrays'

    def main():
        faces = context.load(arrays / f'polygon_geometry_N{n}')['faces']
        by_owner = context.report(arrays / f'routed_wall_N{n}')
        rings = np.rint(context.gu.build()[1][:,0]*n).astype(np.int64)
        ring_counts = np.zeros(n+1, np.int64)
        for pieces in by_owner:
            for piece in pieces:
                rr = jax.device_put(rings,piece.rows.device)[piece.rows[:,0].astype(jnp.int64) % len(rings)]
                ring_counts += np.asarray(jnp.bincount(rr,weights=(piece.rows[:,9]==0).astype(jnp.int64),length=n+1), dtype=np.int64)
        hops = _ring_hops(faces,rings,np.flatnonzero(ring_counts))
        hop = np.ones(n+1)
        for r,h in hops.items():
            hop[r] = h
        per_source = [[] for _ in by_owner]
        absolute = relative = 0.
        physical_before = physical_after = changes = 0
        for pieces in by_owner:
            if not pieces:
                continue
            rows,psi,side,ids,flags = (jnp.concatenate([getattr(p, key) for p in pieces])
                                       for key in ('rows','flux','side','ids','flag'))
            dest = rows.device
            targets = _targets(rows,side,ids,jax.device_put(hop,dest),jax.device_put(rings,dest),context.merge_fraction)
            merged, summed, count, _ = _combine(rows,psi,targets,ids,flags)
            changed = int((count > 1).sum())
            if changed:
                ix = jnp.nonzero(count > 1,size=changed)[0]
                field, mag, _, valid = context.field.owner_metric(merged[ix,1:4])
                if not bool(valid.all()):
                    raise ValueError('Invalid field on merged wall rows')
                beta = field[:,2]
                merge_extrema(context.evaluator,(float(beta.min()),float(beta.max()),float(merged[ix,1].max())))
                merged = merged.at[ix,6].set(summed[ix]/mag).at[ix,7].set(jnp.sign(field[:,0]))
            owner = rows[:,0].astype(jnp.int64) % len(rings)
            key = 2*owner+(side+1)//2
            physical = rows[:,9] == 0
            before = jnp.bincount(key,weights=jnp.where(physical,psi,0.),length=2*len(rings))
            after = jnp.bincount(key,weights=jnp.where(physical,summed,0.),length=2*len(rings))
            delta = jnp.abs(after-before)
            absolute = max(absolute,float(delta.max()))
            relative = max(relative,float((delta/jnp.maximum(jnp.abs(before),1e-12)).max()))
            physical_before += int(physical.sum())
            physical_after += int(((count>0)&physical).sum())
            changes += changed
            start = 0
            for piece in pieces:
                size = len(piece.rows)
                valid = count[start:start+size]>0
                nvalid = int(valid.sum())
                if nvalid:
                    ix = jnp.nonzero(valid,size=nvalid)[0]+start
                    per_source[piece.source].append((ids[ix], merged[ix]))
                start += size
        if relative > 1e-12 or absolute > 1e-12:
            raise ArithmeticError(f'Wall merge changed owner-side fluxes by {absolute} ({relative} relative)')
        blocks = []
        for pieces in per_source:
            if pieces:
                dest = pieces[0][0].device
                ids, rows = (jnp.concatenate([jax.device_put(v,dest) for v in group]) for group in zip(*pieces))
                blocks.append(rows[jnp.argsort(ids)])
        context.dump(arrays / f'merged_N{n}_c{context.merge_fraction:g}',dict(wall=RowBlocks(blocks,10)))
        context.dump(context.out / f'merge_N{n}',dict(complete=True,physical_before=physical_before,
                     physical_after=physical_after,merged_targets=changes,
                     balance_absolute_max=absolute,balance_relative_max_floor1e12=relative,h_hop_by_ring=hops))
        context.discard(arrays / f'routed_wall_N{n}')
        context.log(f'N{n} merge complete; {changes} merged targets, flux balance {relative:g}')

    return {'main': main}
