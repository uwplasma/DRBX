"""base polygon and wall classification/repaired polygon and merged wall rows bundle numerics bound to explicit local inputs.

"""
from ._classes import MIDPOINT_WALL_CLASSES, REACH_CLASSES, REACH_OUTPUT_STEMS
import numpy as np
import jax


def bind(context):
    N = context.N
    TAU = context.TAU
    HOP = context.HOP
    ROOT = context.root
    OUT = context.out
    EVALUATOR = context.evaluator
    gu = context.gu
    Lookup = context.Lookup
    load = context.load
    save = context.save
    dump = context.dump
    log = context.log
    metric_chunks = context.metric_chunks
    def overlaps(p,c,selected=None):
        ids = range(len(p['xy'])) if selected is None else np.flatnonzero(selected)
        return [row for _, rows in context.triangle_chunks(c,ids,p,None) for row in rows]

    def classpath(name,k):return ROOT/(f'base_polygon/arrays/{REACH_OUTPUT_STEMS[name][0]}_{k}')


    def main(k):
     dest=OUT/f'plane_data/geometry_N{N}_{k}'
     ev=EVALUATOR;cache=Lookup();cells=gu.build()[1];gap_centroid_trace_audit=load(OUT/f'arrays/gap_centroid_trace_audit_N{N}_{k}');ids=gap_centroid_trace_audit['parent'];validation=[];faceout=[];faceflux=[];walls=[];wp=[];ws=[];flags=[];overrides=[];changed=[]
     old=load(ROOT/f'base_polygon/arrays/geometry_{k}');oldface=old['faces'];oldw=old;oldvr=context.report(ROOT/f'base_polygon/plane_data/interpolation_{k}');oldkind=old['wall_kind'];oldside=old['wall_side'];oldwp=old['wall_flux']
     facekeep=~np.isin(np.asarray(old['face_parent']),ids);wallkeep=np.ones(len(oldw['wall']),bool);new_face_blocks=[]
     for c,name in enumerate(REACH_CLASSES[:3]):
      changed_ids=ids
      extra=OUT/f'supplemental_tiny_gaps_N{N}'
      if c>0 and context.has(extra):changed_ids=np.r_[ids,[r['parent'] for r in context.report(extra)['parents'] if r['plane']==k]]
      new=load(OUT/f'arrays/{REACH_OUTPUT_STEMS[name][1]}_N{N}_{k}')
      select=np.isin(new['parent'],changed_ids)
      if c==0:
       for _, blocks in context.triangle_chunks(0,np.flatnonzero(select),new,None,
              face_field=context.field,face_frame=((k+1)*HOP,k*gu.P,(k+1)*gu.P)):
        new_face_blocks.extend(blocks)
       continue
      old_remove=(oldkind==1)&(oldside==(1 if c==1 else -1))&np.isin(old['wall_parent'],changed_ids)
      wallkeep[old_remove]=False
      rr=overlaps(new,c,select)
      if not rr:continue
      q=np.array([r[4] for r in rr]);q[:,2]=(k+1)*HOP;met=metric_chunks(ev,q);flux=np.array([r[2] for r in rr])*abs(met['J']*met['B'][:,2])/q[:,0]
      for j,(i,owners,area,bary,_,poly) in enumerate(rr):
       reach=0 if c==1 else 1;hit=1-reach;sg=1 if c==1 else -1;owner=owners[0];hits=new['wallhit'][i,:,hit];angles=hits[:,1:].copy();angles=angles[0]+(angles-angles[0]+np.pi)%TAU-np.pi;wallpoint=np.r_[1.,(bary@angles)%TAU];ra=float(bary@new['arcs'][i,:,reach]);ell=ra+float(bary@new['hitell'][i,:,hit]);span=np.ptp(poly@angles,axis=0)/np.array([cells[owner,3]-cells[owner,2],HOP]);trace=cache.ray(tuple(q[j]),sg*.5*HOP);valid=trace is not None and trace['hit'];dist=None;er=None
       if valid:dist=float(np.linalg.norm(((wallpoint[1:]-trace['wall'][1:]+np.pi)%TAU-np.pi)/np.array([cells[owner,3]-cells[owner,2],HOP])));er=abs(ell-ra-trace['wall_length'])/max(ra+trace['wall_length'],1e-12)
       flag=bool((span>1).any() or (valid and dist>.25));override=flag and valid
       if override:wallpoint=trace['wall'].copy();wallpoint[0]=1.;ell=ra+trace['wall_length']
       assert np.isfinite(wallpoint).all() and ell>0
       walls.append(np.r_[(k+(c==2))*gu.P+owner,wallpoint,bary@new['maps'][i,:,reach],flux[j],0.,ell,0.]);wp.append(flux[j]);ws.append(sg);flags.append(flag);overrides.append(override);validation.append(dict(cls=MIDPOINT_WALL_CLASSES[name],strip=k,parent=int(new['parent'][i]),owner=int(owner),side=sg,flux=float(flux[j]),vertex_span_theta_cells=float(span[0]),vertex_span_eta_cells=float(span[1]),barycentre_cached=trace is not None,barycentre_hit=bool(valid),wall_distance_cells=dist,relative_ell_error=er,grazing_flag=flag,used_traced_barycentre=override))
     nw=np.asarray(walls).reshape(-1,10)
     if len(nw):m=metric_chunks(ev,nw[:,1:4]);nw[:,6]/=m['M'];nw[:,7]=np.sign(m['B'][:,0])
     dev=oldface.device
     kept = np.flatnonzero(facekeep)
     count = len(kept) + sum(len(block[0]) for block in new_face_blocks)
     context.require(3 * count * 13 * 8, "joint plane face packing")
     # Keep original ordinals first, then append the repaired fragments in producer order.
     def combine(original, column):
      rows = [np.asarray(original)[kept]]
      rows.extend(np.asarray(block[column]) for block in new_face_blocks)
      return jax.device_put(np.concatenate(rows), dev)
     fullf = combine(oldface, 0)
     fullfp = combine(old['face_flux'], 1)
     mapping = np.full(len(fullf), -1, dtype=np.int64)
     mapping[:len(kept)] = kept
     fullw=np.vstack([oldw['wall'][wallkeep],nw]);allpsi=np.r_[oldwp[wallkeep],wp];alls=np.r_[oldside[wallkeep],ws].astype(int);allk=np.r_[oldkind[wallkeep],np.ones(len(nw),int)];allflags=np.r_[oldw['grazing_flag'][wallkeep],flags];allover=np.r_[oldw['used_traced_barycentre'][wallkeep],overrides]
     save(OUT/f'arrays/geometry_N{N}_{k}',faces=fullf,face_flux=fullfp,wall=fullw,wall_flux=allpsi,wall_side=alls,wall_kind=allk,grazing_flag=allflags,used_traced_barycentre=allover,old_face_index=mapping)
     dump(dest,dict(complete=True,N=N,plane=k,untouched_both_planes_reached_rows=len(kept),removed_both_planes_reached_rows=len(oldface)-len(kept),new_both_planes_reached_rows=len(fullf)-len(kept),new_midpoint_wall_row_count=len(nw),wall_interpolation=validation,new_rays=0))
     log(f'N{N} geometry plane{k}: {len(kept)} face rows retained, {len(oldface)-len(kept)} replaced by {len(fullf)-len(kept)}; no rays')


    return {'classpath': classpath, 'main': main}
