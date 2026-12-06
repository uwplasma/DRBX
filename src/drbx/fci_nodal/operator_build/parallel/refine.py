"""Trace and splice one level of plane-seeded wall refinement."""
from ._classes import PLANE_WALL_STEM
import numpy as np


def bind(context, plane_mesh, clip_plane_seeded_wall):
    NP = context.NP
    HOP = context.HOP
    OUT = context.out
    EVALUATOR = context.evaluator
    book = context.book
    trace_cached = context.trace_cached
    load = context.load
    save = context.save
    dump = context.dump
    log = context.log
    seeds = context.seeds
    transform = context.transform

    def main(plane=None):
        done = OUT / (f'refinement_{plane}' if plane is not None else 'refinement')
        requested = context.report(OUT / 'plane_data/refinement_targets')
        rows = []
        if requested:
            base = plane_mesh()
            for k in ([plane] if plane is not None else range(NP)):
                for sg in (-1, 1):
                    cells = {r['cell'] for r in requested if r['plane'] == k and r['side'] == sg}
                    if not cells:
                        continue
                    wanted = np.isin(base['owner'], list(cells))
                    triangles = base['xy'][base['tri'][wanted]]
                    tri, owners = [], []
                    for (a, b, c), owner in zip(triangles, base['owner'][wanted]):
                        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
                        tri.extend([[a,ab,ca], [ab,b,bc], [ca,bc,c], [ab,bc,ca]])
                        owners.extend([owner] * 4)
                    if not tri:
                        raise RuntimeError(('refinement owner missing from all-band mesh', k, sg, cells))
                    xy, inverse = np.unique(np.asarray(tri).reshape(-1, 2), axis=0, return_inverse=True)
                    mesh = dict(plane_xy=xy, plane_tri=inverse.reshape(-1, 3), plane_owner=np.array(owners))
                    actual, _ = transform(xy, 'plane')
                    calls_before = len(book()['calls'])
                    vertices = f'base polygon and wall classification refine plane{k} side{sg} vertices'
                    bisect = f'base polygon and wall classification plane_seeded_wall_rows plane{k} side{sg} bisect'
                    observations = trace_cached(EVALUATOR, seeds(actual, (k+.5)*HOP), sg*.5*HOP, vertices)
                    new = clip_plane_seeded_wall(EVALUATOR, mesh, k, sg, observations)
                    path = OUT / f'arrays/{PLANE_WALL_STEM}_{k}_{sg}'
                    old = load(path)
                    keep = ~np.isin(old['owner'], list(cells))
                    fan_keep = keep[old['fanrow']]
                    row_map = np.cumsum(keep)-1
                    out = {f: np.concatenate([old[f][fan_keep], new[f]]) for f in ('fans', 'wallhit', 'hitell')}
                    out.update((f, np.concatenate([old[f][keep], new[f]])) for f in ('owner', 'parent'))
                    out['fanrow'] = np.r_[row_map[old['fanrow'][fan_keep]], new['fanrow'] + int(keep.sum())]
                    out['boundary_edges'] = int(old['boundary_edges']) + int(new['boundary_edges'])
                    save(path, **out)
                    unit = dict(complete=True, plane=k, side=sg, cells=sorted(cells), found_rows=len(new['owner']),
                                replaced_rows=np.flatnonzero(~keep),
                                new_rays=sum(c['rays'] for c in book()['calls'][calls_before:]
                                             if c['label'] == vertices or c['label'].startswith(bisect)))
                    dump(OUT / f'plane_data/refine_{k}_{sg}', unit)
                    rows.append(unit)
        dump(done, dict(complete=True, criterion='positive residual/Phi>1% and no plane_seeded_wall_rows; one level only',
                        units=rows))
        log(f'one-level refinement complete; {len(requested)} first-period cellsides')

    return main
