"""Merge short wall pieces beside their owner, then restore canonical row order."""

import jax
import jax.numpy as jnp
import numpy as np

from ...geometry_build.indexed import RowBlocks
from ._rays import merge_extrema


_MAX_NEIGHBOR_PAIRS = 65536


def _targets(rows, side, ids, hop, rings, fraction):
    owner = rows[:,0].astype(np.int64)
    ring = rings[owner % len(rings)]
    short = (rows[:,9] == 0) & (rows[:,8] < fraction * hop[ring])
    targets = np.arange(len(rows))
    if not np.any(short):
        return targets

    key = (2 * owner + (side + 1) // 2)*2 + (rows[:,9] != 0)
    order = np.lexsort((ids, key))
    keys = key[order]
    queries = np.flatnonzero(short[order])
    starts = np.searchsorted(keys, keys[queries], side='left')
    ends = np.searchsorted(keys, keys[queries], side='right')
    feet = rows[order,4:6]
    eligible = (rows[order,9] == 0) & ~short[order]

    # Batch similar-sized groups to bound the temporary distance matrix.
    count = ends - starts
    widths = 1 << np.ceil(np.log2(count)).astype(np.int64)
    for width in np.unique(widths):
        group = np.flatnonzero(widths == width)
        chunk = max(1, _MAX_NEIGHBOR_PAIRS // width)
        offsets = np.arange(width)
        for start in range(0, len(group), chunk):
            batch = group[start:start+chunk]
            neighbors = starts[batch,None] + np.minimum(offsets, count[batch,None]-1)
            delta = feet[neighbors] - feet[queries[batch],None]
            distance = np.sum(delta*delta, axis=-1)
            valid = (offsets < count[batch,None]) & eligible[neighbors] & np.isfinite(distance)
            # Ties use the first source ID. Without an eligible neighbor,
            # the first row of the owner-side group remains the target.
            winner = np.argmin(np.where(valid, distance, np.inf), axis=1)
            targets[order[queries[batch]]] = order[starts[batch]+winner]
    return targets


def _combine(rows, flux, targets, ids):
    # Unbuffered additions preserve canonical source-row order within each target.
    order = np.argsort(ids, kind="stable")
    counts = np.bincount(targets, minlength=len(rows))
    sums = np.zeros_like(flux)
    np.add.at(sums, targets[order], flux[order])
    changed = counts > 1
    sources = order[changed[targets[order]]]
    dest = targets[sources]
    ref = rows[dest,2:4]
    angles = ref + (rows[sources,2:4]-ref+np.pi) % (2*np.pi) - np.pi
    fields = np.column_stack((angles,rows[sources,4:6],rows[sources,8]))
    values = np.zeros((len(rows), 5), dtype=rows.dtype)
    np.add.at(values, dest, (flux[sources]/sums[dest])[:,None] * fields)
    merged = rows.copy()
    merged[changed,1] = 1.
    merged[changed,2:4] = values[changed,:2] % (2*np.pi)
    merged[changed,4:6] = values[changed,2:4]
    merged[changed,8] = values[changed,4]
    return merged, sums, counts


def _ring_hops(faces, rings, needed):
    # All symmetry copies share path length. The median of the source sample
    # equals the median of those same values repeated for each field period.
    samples = {int(r): [] for r in needed}
    for block in faces.blocks:
        rows = np.asarray(block)
        incident = rings[rows[:,:2].astype(np.int64) % len(rings)]
        for ring, parts in samples.items():
            include = (incident[:,0] == ring) | (incident[:,1] == ring)
            if np.any(include):
                parts.append(rows[include,9])
    for ring, parts in samples.items():
        if not parts:
            raise ValueError(f'Wall ring {ring} has no incident face')
    return {ring: float(np.median(np.concatenate(parts))) for ring, parts in samples.items()}


def bind(context):
    n = context.N
    arrays = context.out / 'arrays'

    def main():
        faces = context.load(arrays / f'polygon_geometry_N{n}')['faces']
        by_owner = context.report(arrays / f'routed_wall_N{n}')
        rings = np.rint(context.gu.build()[1][:,0]*n).astype(np.int64)
        wall_rings = np.zeros(n+1, bool)
        for pieces in by_owner:
            for piece in pieces:
                rows = np.asarray(piece.rows)
                rr = rings[rows[:,0].astype(np.int64) % len(rings)]
                wall_rings[rr[rows[:,9] == 0]] = True
        hops = _ring_hops(faces,rings,np.flatnonzero(wall_rings))
        hop = np.ones(n+1)
        for r,h in hops.items():
            hop[r] = h
        per_source = [[] for _ in by_owner]
        absolute = relative = 0.
        physical_before = physical_after = changes = 0
        for pieces in by_owner:
            if not pieces:
                continue
            dest = pieces[0].rows.device
            rows,psi,side,ids = (np.concatenate([np.asarray(getattr(p, key)) for p in pieces])
                                for key in ('rows','flux','side','ids'))
            targets = _targets(rows,side,ids,hop,rings,context.merge_fraction)
            merged, summed, count = _combine(rows,psi,targets,ids)
            ix = np.flatnonzero(count > 1)
            changed = len(ix)
            if changed:
                field, mag, _, valid = context.field.owner_metric(jax.device_put(merged[ix,1:4],dest))
                if not bool(valid.all()):
                    raise ValueError('Invalid field on merged wall rows')
                beta = field[:,2]
                merge_extrema(context.evaluator,(float(beta.min()),float(beta.max()),float(merged[ix,1].max())))
                merged[ix,6] = summed[ix]/np.asarray(mag)
                merged[ix,7] = np.sign(np.asarray(field[:,0]))
            owner = rows[:,0].astype(np.int64) % len(rings)
            key = 2*owner+(side+1)//2
            physical = rows[:,9] == 0
            before = np.bincount(key,weights=np.where(physical,psi,0.),minlength=2*len(rings))
            after = np.bincount(key,weights=np.where(physical,summed,0.),minlength=2*len(rings))
            delta = np.abs(after-before)
            absolute = max(absolute,float(delta.max()))
            relative = max(relative,float((delta/np.maximum(np.abs(before),1e-12)).max()))
            physical_before += int(physical.sum())
            physical_after += int(((count>0)&physical).sum())
            changes += changed
            start = 0
            for piece in pieces:
                size = len(piece.rows)
                ix = np.flatnonzero(count[start:start+size]>0)+start
                if len(ix):
                    per_source[piece.source].append((ids[ix], merged[ix], dest))
                start += size
        if relative > 1e-12 or absolute > 1e-12:
            raise ArithmeticError(f'Wall merge changed owner-side fluxes by {absolute} ({relative} relative)')
        blocks = []
        for pieces in per_source:
            if pieces:
                ids, rows, devices = zip(*pieces)
                order = np.argsort(np.concatenate(ids), kind='stable')
                blocks.append(jax.device_put(np.concatenate(rows)[order],devices[0]))
        context.dump(arrays / f'merged_N{n}_c{context.merge_fraction:g}',dict(wall=RowBlocks(blocks,10)))
        context.dump(context.out / f'merge_N{n}',dict(complete=True,physical_before=physical_before,
                     physical_after=physical_after,merged_targets=changes,
                     balance_absolute_max=absolute,balance_relative_max_floor1e12=relative,h_hop_by_ring=hops))
        context.discard(arrays / f'routed_wall_N{n}')
        context.log(f'N{n} merge complete; {changes} merged targets, flux balance {relative:g}')

    return {'main': main}
