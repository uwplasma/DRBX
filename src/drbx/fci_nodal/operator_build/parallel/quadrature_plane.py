"""base polygon and wall classification/repaired polygon and merged wall rows bundle numerics bound to explicit local inputs.

"""
import numpy as np
import time
from scipy.special import roots_legendre


def bind(context, midpoint_mesh):
    TAU = context.TAU
    HOP = context.HOP
    OUT = context.out
    EVALUATOR = context.evaluator
    gu = context.gu
    load = context.load
    save = context.save
    dump = context.dump
    log = context.log
    relative = context.relative
    sample = context.sample
    seeds = context.seeds
    metric_chunks = context.metric_chunks

    def main(k):
     dest=OUT/f'plane_data/quadrature_{k}'
     start=time.time();ev=EVALUATOR;fl=context.field.flux;q=seeds(midpoint_mesh()['xy'][::19],(k+.5)*HOP);met=metric_chunks(ev,q);err=relative(fl(q),met['J'][:,None]*met['B']);assert err<=1e-10,err
     ladder=[];prior=None
     for order in [8,16,32,64,96]:
      p=context.field.cell_flux(gu.build()[1],(k+.5)*HOP,order);change=None if prior is None else float(np.max(abs(p-prior)/np.maximum(abs(p),1e-12)));ladder.append(dict(order=order,max_cell_relative_change=change,total=float(p.sum())));prior=p
      if change is not None and change<1e-10:break
     save(OUT/f'arrays/phi_{k}',phi=p,cells=gu.build()[1])
     z=load(OUT/f'plane_data/wall_quad_{k}');q=z['seed'].copy();q[:,0]=1.;b=fl(q);signed=z['weight']*b[:,0];incoming=float(-signed[signed<0].sum());outgoing=float(signed[signed>0].sum());canonical=z['hit']&(z['sign']>0);ids=np.flatnonzero(canonical);sf=np.abs(z['weight']*fl(z['seed'])[:,0]);ratio=np.ones(len(z['seed']));x,w=roots_legendre(8);x=(x+1)/2;w/=2
     if len(ids):
      zz={k:v[ids] for k,v in z.items()};extent=abs((zz['wall'][:,2]-zz['seed'][:,2]+np.pi)%TAU-np.pi)/abs(zz['delta']);exponent=np.zeros(len(ids))
      for i,(t,wt) in enumerate(zip(x,w)):
       pt=zz["wall_samples"][:,i];q=np.c_[np.linalg.norm(pt[:,:2],axis=1),np.arctan2(pt[:,1],pt[:,0])%TAU,(zz['seed'][:,2]+zz['delta']*extent*t)%TAU];exponent+=wt*context.field.transport(q)
      ratio[ids]=np.exp(zz['delta']*extent*exponent)
     slentry=float(sf[ids].sum());slexit=float((sf[ids]*ratio[ids]).sum());qref=z['endpoint'].copy();qref[:,2]%=TAU
     save(OUT/f'arrays/wall_reference_{k}',seed=z['seed'],endpoint=qref,wall=z['wall'],hit=z['hit'],source_flux=sf,transport_ratio=ratio,canonical=canonical,sign=z['sign'],delta=z['delta'])
     rec=dict(complete=True,plane=k,seconds=time.time()-start,phi_ladder=ladder,flux_density_identity=err,surface_influx=incoming,surface_outflux=outgoing,surface_absolute_flux=incoming+outgoing,signed_inward_flux=incoming-outgoing,sliver_entry_flux=slentry,sliver_exit_flux=slexit,physical_reference=incoming+outgoing-slentry-slexit,plane_reaching_surface_flux=float(sf[~z['hit']].sum()),canonical_slivers=len(ids),surface_rule='q3 on 3N/2 x 6 strip patches; canonical sliver exit uses unchanged 8-point divergence transport; legacy gathered geometry products-anchor completion unavailable');dump(dest,rec);log(f'plane {k} quadrature complete in {rec["seconds"]:.1f}s; no traces')


    return {'main': main}
