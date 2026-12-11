"""base polygon and wall classification/repaired polygon and merged wall rows bundle numerics bound to explicit local inputs.

"""
from ._classes import REACH_CLASSES, REACH_OUTPUT_STEMS
import numpy as np


def bind(context):
    N = context.N
    NP = context.NP
    HOP = context.HOP
    ROOT = context.root
    OUT = context.out
    EVALUATOR = context.evaluator
    load = context.load
    dump = context.dump
    log = context.log
    sample = context.sample
    seeds = context.seeds
    moment = context.moment

    def main():
     rows=[];detail=[]
     for k in range(NP):
      p=load(ROOT/(f'base_polygon/plane_data/midpoint_trace_vertices_{k}'));tri=p['xy'][p['tri']];area=[];point=[]
      area, _, point = context.triangle_moments(tri, 'half')
      area=np.array(area);represented=np.zeros_like(area)
      for name in REACH_CLASSES:
       z=load(ROOT/(f'base_polygon/arrays/{REACH_OUTPUT_STEMS[name][0]}_{k}'))
       weights, _, _ = context.triangle_moments(z['xy'], 'half')
       np.add.at(represented, z['parent'], weights)
      gap=area-represented;classes=np.array([len(np.unique(p['classes'][ii])) for ii in p['tri']]);q=seeds(np.asarray(point),(k+1)*HOP);density=abs(context.field.flux(q)[:,2])/q[:,0];rad=np.linalg.norm(np.asarray(point),axis=1);sample=np.where(rad>=1-.016/N,'outer_0016h',np.where(rad>=1-.16/N,'0016h_to_016h','below_016h'))
      for nc in np.unique(classes):
       for r in np.unique(sample):
        m=(classes==nc)&(sample==r)
        if m.any():rows.append(dict(strip=k,vertex_classes=int(nc),radial_layer=r,triangles=int(m.sum()),source_area=float(area[m].sum()),missing_area=float(np.maximum(gap[m],0).sum()),overlap_area=float(np.maximum(-gap[m],0).sum()),net_gap_area=float(gap[m].sum()),midpoint_gap_flux_proxy=float((gap[m]*density[m]).sum())))
      for j in np.flatnonzero(gap>1e-10):detail.append(dict(strip=k,parent=int(j),vertex_classes=int(classes[j]),theta=float(q[j,1]),rho=float(q[j,0]),gap_area=float(gap[j]),area_fraction=float(gap[j]/area[j])))
     dump(OUT/f'partition_N{N}',dict(complete=True,N=N,scope='full source band',rows=rows,gap_parents=detail,new_rays=0,note='Area deficit is measured from saved class polygons; midpoint gap flux is only a proxy, not an allocated landing flux or causal delta decomposition.'))
     log(f'N{N} source partition audit complete; no rays')


    return {'main': main}
