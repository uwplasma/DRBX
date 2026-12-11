"""base polygon and wall classification/repaired polygon and merged wall rows bundle numerics bound to explicit local inputs.

"""
from ._classes import PLANE_WALL_STEM, REACH_CLASSES, REACH_OUTPUT_STEMS
import numpy as np
import time
from scipy.special import roots_legendre


def bind(context, midpoint_mesh, plane_mesh, midpoint_observe, clip_class, clip_plane_seeded_wall, plane_seeds):
    N = context.N
    NP = context.NP
    TAU = context.TAU
    HOP = context.HOP
    DISK_ANGLES = context.disk_angles
    OUT = context.out
    EVALUATOR = context.evaluator
    gu = context.gu
    trace_cached = context.trace_cached
    save = context.save
    log = context.log

    def main(k):
        assert 0 <= k < NP
        started = time.monotonic()
        ev = EVALUATOR
        mesh = midpoint_mesh()
        observations = midpoint_observe(ev, mesh['xy'], k, f'base polygon and wall classification midpoint{k} vertices')
        vertices = dict(mesh, **observations)
        save(OUT / f'plane_data/midpoint_trace_vertices_{k}', **vertices)
        counts = np.bincount(vertices['classes'], minlength=4)
        assert np.all(vertices['classes'][:DISK_ANGLES] == 0), ('Artificial boundary hits wall; expand band', k)
        for cls, name in enumerate(REACH_CLASSES):
            save(OUT / f'arrays/{REACH_OUTPUT_STEMS[name][0]}_{k}', **clip_class(ev, vertices, k, cls))

        mesh = plane_mesh()
        plane = dict(plane_xy=mesh['xy'], plane_tri=mesh['tri'], plane_owner=mesh['owner'])
        for sign in (-1, 1):
            observations = trace_cached(ev, plane_seeds(mesh, k), sign * .5 * HOP,
                                        f'base polygon and wall classification plane_seeded_wall_rows plane{k} side{sign} vertices')
            wall = clip_plane_seeded_wall(ev, plane, k, sign, observations)
            save(OUT / f'arrays/{PLANE_WALL_STEM}_{k}_{sign}', **wall)
            del observations

        seeds, weights, sign, delta = wall_quad_requests(k, ev)
        wall_quad = trace_cached(ev, seeds, delta, f'base polygon and wall classification wall quad strip{k}', wall_quadrature=True)
        save(OUT / f'plane_data/wall_quad_{k}', **wall_quad, weight=np.asarray(weights), sign=sign)
        log(f'Plane {k} traced in {time.monotonic()-started:.1f}s, midpoint class counts {counts.tolist()}')

    def wall_quad_requests(k,ev):
     x,w=roots_legendre(3);x=(x+1)/2;w/=2;nt=3*N//2;q=[];ww=[]
     for i in range(nt):
      for j in range(6):
       for a,wa in zip(x,w):
        for b,wb in zip(x,w):q.append([1-1e-10,(i+a)*TAU/nt,(k+.5+(j+b)/6)*HOP]);ww.append(TAU/nt*HOP/6*wa*wb)
     q=np.asarray(q);met=context.metric_chunks(ev,q);sg=-np.sign(met['B'][:,0]/met['B'][:,2]);delta=(k+.5+(sg>0))*HOP-q[:,2]
     return q,ww,sg,delta

    return {'main': main, 'wall_quad_requests': wall_quad_requests}
