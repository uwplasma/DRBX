"""base polygon and wall classification/repaired polygon and merged wall rows bundle numerics bound to explicit local inputs.

"""
from hashlib import sha256

from ._rays import merge_extrema
from ._classes import MIDPOINT_WALL_CLASSES, PLANE_WALL_STEM, REACH_CLASSES, REACH_OUTPUT_STEMS
import numpy as np
import time
import jax
import jax.numpy as jnp


def _wall_fan_fluxes(context, path, fans, eta):
    """Return order-eight magnetic fluxes in saved triangle order."""
    if not len(fans):
        return np.empty(0)

    signature = sha256(b'wall-fan-flux-order8-v2')
    for array in (np.asarray(eta), fans, context.BQ8, context.WQ8):
        signature.update(array.dtype.str.encode('ascii'))
        signature.update(str(array.shape).encode('ascii'))
        signature.update(np.ascontiguousarray(array).reshape(-1).view(np.uint8))
    identity = signature.hexdigest()

    if context.has(path):
        cached = context.load(path)
        if cached['signature'].item() == identity:
            merge_extrema(context.evaluator, cached['extrema'])
            return cached['fluxes']

    block_size = context.wall_block_size
    results = (context.field.wall_flux(fans[start:start + block_size], eta,
                              context.BQ8, context.WQ8)
               for start in range(0, len(fans), block_size))
    fluxes = []
    beta_min, beta_max, max_u = np.inf, -np.inf, 0.
    for values, extrema in results:
        merge_extrema(context.evaluator, extrema)
        fluxes.append(values)
        beta_min = min(beta_min, extrema[0])
        beta_max = max(beta_max, extrema[1])
        max_u = max(max_u, extrema[2])
    fluxes = np.concatenate(fluxes)
    context.save(path, signature=identity, extrema=[beta_min, beta_max, max_u], fluxes=fluxes)
    return fluxes


def bind(context):
    N = context.N
    TAU = context.TAU
    HOP = context.HOP
    OUT = context.out
    EVALUATOR = context.evaluator
    gu = context.gu
    Lookup = context.Lookup
    load = context.load
    save = context.save
    dump = context.dump
    log = context.log
    seeds = context.seeds
    moment = context.moment
    triangle_chunks = context.triangle_chunks
    metric_chunks = context.metric_chunks

    def main(k):
     path=OUT/f'plane_data/geometry_{k}'
     start=time.time();ev=EVALUATOR;cells=gu.build()[1];cache=Lookup();walls=[];wp=[];kinds=[];sides=[];validation=[];classes={};face_blocks=[];wall_source=[]
     def wallgeom(cls,sg,owner,flux,foot,ell,hits,bary,poly,qref,reacharc=0.):
      angles=hits[:,1:].copy();angles=angles[0]+(angles-angles[0]+np.pi)%TAU-np.pi;wi=np.r_[1.,(bary@angles)%TAU];width=np.array([cells[owner,3]-cells[owner,2],HOP]);span=np.ptp(poly@angles,axis=0)/width;trace=cache.ray(qref,sg*.5*HOP);valid=trace is not None and bool(trace['hit']);dist=er=None
      if valid:
       trlen=reacharc+float(trace['wall_length']);dist=float(np.linalg.norm(((wi[1:]-trace['wall'][1:]+np.pi)%TAU-np.pi)/width));er=abs(ell-trlen)/max(trlen,1e-12)
      flag=bool((span>1).any() or (valid and dist>.25));override=flag and valid
      if override:wi=trace['wall'].copy();wi[0]=1.;ell=trlen
      plane=k if cls!=MIDPOINT_WALL_CLASSES[REACH_CLASSES[2]] else k+1
      rec=dict(cls=cls,strip=k,plane=plane,side=sg,owner=int(owner),ring=int(round(cells[owner,0]*N)),flux=float(flux),vertex_span_theta_cells=float(span[0]),vertex_span_eta_cells=float(span[1]),barycentre_cached=trace is not None,barycentre_hit=valid,wall_distance_cells=dist,relative_ell_error=er,grazing_flag=flag,used_traced_barycentre=override,flagged_without_hit=flag and not valid)
      # Store flux temporarily; convert to mu in one vectorized field evaluation.
      walls.append(np.r_[plane*gu.P+owner,wi,foot,flux,0.,ell,0.]);wp.append(flux);sides.append(sg);kinds.append(2 if cls==PLANE_WALL_STEM else 1);validation.append(rec)
     for c,name in enumerate(REACH_CLASSES):
      p=load(OUT/f'arrays/{REACH_OUTPUT_STEMS[name][0]}_{k}');records=[];areas=[];points=[];barys=[]
      face_args = dict(face_field=context.field, face_frame=((k+1)*HOP,k*gu.P,(k+1)*gu.P)) if c==0 else {}
      for moments,rows in triangle_chunks(c,range(len(p['xy'])),p,(k+1)*HOP,**face_args):
       for a,b,pt in moments:areas.append(a);points.append(pt);barys.append(b)
       (face_blocks if c==0 else records).extend(rows)
      if points:
       q=seeds(np.asarray(points),(k+1)*HOP);met=metric_chunks(ev,q);flux=np.asarray(areas)*abs(met['J']*met['B'][:,2])/q[:,0];classes[name]=dict(area=float(sum(areas)),flux=float(sum(flux)),triangles=len(areas))
      else:classes[name]=dict(area=0.,flux=0.,triangles=0)
      if records:
       q=np.array([r[4] for r in records]);met=metric_chunks(ev,q);flux=np.array([r[2] for r in records])*abs(met['J']*met['B'][:,2])/q[:,0]
       for j,(i,owners,area,bary,q,poly) in enumerate(records):
        sg=1 if c==1 else -1;reach=0 if c==1 else 1;hit=1-reach;ra=float(bary@p['arcs'][i,:,reach]);wallgeom(MIDPOINT_WALL_CLASSES[name],sg,int(owners[0]),float(flux[j]),bary@p['maps'][i,:,reach],ra+float(bary@p['hitell'][i,:,hit]),p['wallhit'][i,:,hit],bary,poly,q,ra)
        wall_source.append(p['parent'][i])
     for sg in [-1,1]:
      p=load(OUT/f'arrays/{PLANE_WALL_STEM}_{k}_{sg}')
      fluxes = _wall_fan_fluxes(context, OUT/f'plane_data/wall_flux_integrals_{k}_{sg}',
                                p['fans'], (k+.5)*HOP)
      det=gu.cross(p['fans'][:,1]-p['fans'][:,0],p['fans'][:,2]-p['fans'][:,0])
      fan_area, fan_bary, fan_point = context.triangle_moments(p['fans'], 'plane')
      valid_fans = np.flatnonzero(det > 2e-18)
      fan_rows = np.asarray(p['fanrow'], dtype=np.intp)[valid_fans]
      ordered = valid_fans[np.argsort(fan_rows, kind='stable')]
      offsets = np.r_[0, np.cumsum(np.bincount(fan_rows, minlength=len(p['owner'])))]
      for row,owner in enumerate(p['owner']):
       ids = ordered[offsets[row]:offsets[row + 1]]
       area, barys, points = fan_area[ids], fan_bary[ids], fan_point[ids]
       if not len(area) or sum(area)<=1e-16:continue
       weights=np.array(area)/sum(area);foot=weights@np.asarray(points);coeff=(weights[:,None]*np.asarray(barys)).ravel();hits=p['wallhit'][ids].reshape(-1,3);ell=float(coeff@p['hitell'][ids].ravel());flux=float(fluxes[ids].sum());q=seeds(foot[None],(k+.5)*HOP)[0]
       wallgeom(PLANE_WALL_STEM,sg,int(owner),flux,foot,ell,hits,coeff,np.eye(len(coeff)),q)
     wall=np.array(walls).reshape(-1,10);met=metric_chunks(ev,wall[:,1:4]);wall[:,6]/=met['M'];wall[:,7]=np.sign(met['B'][:,0])
     for r,w in zip(validation,wall):r['sg_side_mismatch']=bool(w[7]!=r['side'])
     device = context.mesh.devices.flat[k % context.mesh.size] if context.mesh is not None else jax.local_devices()[0]
     faces, fpsi, parents = (jnp.concatenate([jax.device_put(v,device) for v in group]) for group in zip(*face_blocks)) if face_blocks else (jnp.empty((0,11),device=device),jnp.empty(0,device=device),jnp.empty(0,jnp.int64,device=device))
     save(OUT/f'arrays/geometry_{k}',faces=faces,face_flux=fpsi,face_parent=parents,wall_parent=np.r_[wall_source,np.full(len(wall)-len(wall_source),-1)].astype(int),wall=wall,wall_flux=np.asarray(wp),wall_kind=np.asarray(kinds),wall_side=np.asarray(sides),grazing_flag=np.array([r['grazing_flag'] for r in validation]),used_traced_barycentre=np.array([r['used_traced_barycentre'] for r in validation]))
     dump(OUT/f'plane_data/interpolation_{k}',validation);rec=dict(complete=True,plane=k,seconds=time.time()-start,classes=classes,faces=len(faces),wall_rows=len(wall),plane_seeded_wall_flux_order=8);dump(path,rec);log(f'plane {k} geometry complete; {rec["seconds"]:.1f}s')


    return main
