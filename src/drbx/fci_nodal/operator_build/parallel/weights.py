"""Deterministic expanded PointCubic, variable supports and owner bank."""
import numpy as np
from ...operators.parallel.weights import POWERS, PointCubic, basis


class BlockRuleStop(ValueError):
 """Stop rule: a 5x5 block contains a node outside the allowed fit-node set."""

class BlockCubic(PointCubic):
 """5x5 logical-block owner fits (the QF undershoot study's BlockCubic.fit ported onto this PointCubic).
 1. Fit as now: PointCubic.fit with rule 'expand_fit_support' (unchanged).
 2. If that support has > 25 nodes and the owner is on the ring block (node_ring >= 0, not the core), replace it by rings
    lo..lo+4 x theta columns j-2..j+2 (periodic in theta), lo = min(max(r-2, r0), r1-4) (shifted inward at the wall);
    owner first, the rest by (distance rounded to 1e-11 h, id). Basis, weights 1/max(|delta|,1), pinv, rank test and
    exactness |C V - I| <= 1e-12 are PointCubic.coefficients unchanged; the owner-preserving row is FitTable unchanged.
 3. Everything else is unchanged. A block node outside the allowed set raises BlockRuleStop (count reported)."""
 def __init__(self,*args,**kw):
  super().__init__(*args,**kw);self.rule='expand_fit_support';self.ring=np.asarray(self.layout.node_ring);self.theta=np.asarray(self.layout.node_theta)
  rings=sorted(set(self.ring[self.ring>=0].tolist()));self.r0,self.r1=rings[0],rings[-1];self.by_ring={}
  for r in rings:ids=np.flatnonzero(self.ring==r);self.by_ring[r]=ids[np.argsort(self.theta[ids],kind='stable')]
  self.replaced={};self.kept_core_long=[];self.sealed={}
 def fit(self,owner):
  plane=int(self.layout.plane(owner))%self.layout.symmetry_period_planes;i=int(owner)-int(self.layout.plane_offsets[int(self.layout.plane(owner))]);key=(plane,i)
  if key in self.fits:return self.fits[key]
  ids,C=super().fit(owner);self.sealed[key]=(len(ids),self.conditions[-1])
  if len(ids)<=25 or key in getattr(self,'trace_owners',set()):return ids,C
  r=int(self.ring[i])
  if r<0:self.kept_core_long.append(key);return ids,C
  ids_b, lo = self.block_support(plane,i)
  res=self.coefficients(ids_b,i)
  if res is None:raise ValueError(('block fit rank or exactness failure',key))
  Cb,cond=res;delta=(self.xy[ids_b]-self.xy[i])*self.N;exact=float(np.max(abs(Cb@basis(delta[1:])-np.eye(len(POWERS)))))
  u=np.hypot(*self.xy[ids_b].T);arc=float(np.max(abs(((self.theta[ids_b]-self.theta[i]+np.pi)%(2*np.pi)-np.pi)*u[0]))*self.N)
  self.replaced[key]=dict(ring=r,sealed_support=len(ids),sealed_condition=self.conditions[-1],condition=cond,radial_reach_h=float(np.max(abs(u-u[0]))*self.N),arc_reach_h=arc,exactness=exact,wall_shifted=bool(r+2>self.r1))
  self.conditions[-1]=cond;self.fits[key]=(ids_b,Cb);return ids_b,Cb

 def block_support(self,plane,i):
  key=(plane,i);r=int(self.ring[i])
  col=self.by_ring[r];j=int(np.flatnonzero(col==i)[0]);n=len(col);lo=min(max(r-2,self.r0),self.r1-4)
  if any(len(self.by_ring[rr])!=n for rr in range(lo,lo+5)):raise ValueError(('ring theta counts differ',key))
  sel=np.array([int(self.by_ring[rr][(j+dj)%n]) for rr in range(lo,lo+5) for dj in range(-2,3)])
  if i not in sel or len(set(sel.tolist()))!=25:raise ValueError(('block selection',key))
  bad=int((~self.allowed[plane,sel]).sum())
  if bad:raise BlockRuleStop(('block node outside the allowed set',key,bad))
  others=sel[sel!=i];dd=np.round(np.linalg.norm(self.xy[others]-self.xy[i],axis=1)*self.N,11);ids_b=np.r_[i,others[np.lexsort((others,dd))]]
  return ids_b, lo


class WallExpandedBlockFit(BlockCubic):
 """One expanded fit per geometric physical-wall owner; block all others."""
 def __init__(self,*args,trace_owners=(),**kw):
  super().__init__(*args,**kw);self.trace_owners=frozenset(trace_owners)


def build_fit_table(layout, used, wall_keys, options):
    """Build each distinct cubic support once across repeated plane topology.

    All launch planes use the same nodal positions and allowed set. A physical
    wall owner may retain a longer support, so its fit is a separate variant.
    """
    from ...operators.parallel.weights import FitTable

    allowed = np.ones((2, layout.P), dtype=bool)
    periods = layout.symmetry_period_planes
    # Two synthetic planes carry the complete pair of fit variants per node.
    # Preserve physical period keys when expanding the inexpensive lookup.
    from dataclasses import replace

    variants = replace(layout, eta_planes=2, nodes=2*layout.P, symmetry_period_planes=2,
                       plane_offsets=np.arange(3, dtype=np.int64)*layout.P)
    wall_nodes = np.unique(wall_keys % layout.P)
    fit = WallExpandedBlockFit(variants, allowed, options.support_widths, options.expand_widths,
                               trace_owners=[(1, int(k)) for k in wall_nodes])
    keys = used % layout.P + np.isin(used, wall_keys) * layout.P
    _prepare_fits(fit, np.unique(keys))
    table = FitTable(fit, np.unique(keys))
    original = table.index[keys]
    table.layout = layout
    table.index = np.full(periods*layout.P, -1, np.int64)
    table.index[used] = original
    return table


def evaluate_rows(table, owners, feet):
    """Evaluate the two-dimensional cubic and its exactness check by record."""
    import jax
    import jax.numpy as jnp
    from ...build_mesh import current_mesh
    from .face_projection import _compile, _placed, _power_capacity

    mesh = current_mesh()
    devices = mesh.size if mesh is not None else 1
    owners = np.asarray(owners, dtype=np.int64)
    keys = table.index[owners % table.layout.period_nodes]
    if np.any(keys < 0):
        raise ValueError("Owner without fit")
    capacity = devices * _power_capacity((len(owners)+devices-1)//devices)
    pos = np.pad(np.arange(len(owners)), (0, capacity-len(owners)), mode="edge")
    k = keys[pos]

    if not hasattr(table, '_evaluate_rows'):
        def evaluate(points, centers, C, Vt):
            xy = (points-centers) * table.N
            d = jnp.stack([xy[...,0]**a * xy[...,1]**b for a,b in POWERS], axis=-1)
            v = jnp.matmul(d[:,None,:], C)[:,0]
            chk = jnp.matmul(v[:,None,:], Vt)[:,0]
            error = jnp.max(jnp.abs(chk-d), axis=1) / jnp.maximum(1.,jnp.max(jnp.abs(d),axis=1))
            return jnp.column_stack((1-v.sum(1),v)), error
        table._evaluate_rows = _compile(evaluate, mesh, 4, 2)
    val, err = table._evaluate_rows(*(_placed(x,mesh) for x in
                        (feet[pos], table.center[k], table.C[k], table.Vt[k])))
    if float(jnp.max(err)) > 1e-12:
        raise ArithmeticError("Cubic polynomial exactness")
    valid = np.arange(table.width) < table.ncol[keys,None]
    col = (owners // table.P * table.P)[:,None] + table.ids[keys]
    return val, col, valid


def _prepare_fits(fit, owners):
    """Fit equal-width stencils together, preserving the ordered radius rules."""
    import jax.numpy as jnp

    from ...build_mesh import current_mesh
    from .face_projection import _compile, _placed, _power_capacity

    mesh = current_mesh()
    devices = mesh.size if mesh is not None else 1
    nodes = owners % fit.P
    widest = max((*fit.widths, *fit.expand_widths))
    # Distances and ties select integer support IDs. Only one search is needed
    # at each geometric node. Shorter candidates are prefixes of this order.
    near = {i:fit.nearest(0,int(i),widest) for i in np.unique(nodes)}

    def coefficients(xy):
        xy = (xy[:,1:]-xy[:,:1])*fit.N
        v = jnp.stack([xy[...,0]**a * xy[...,1]**b for a,b in POWERS],axis=-1)
        weight = 1/jnp.maximum(jnp.linalg.norm(xy,axis=-1),1.)
        u,s,vh = jnp.linalg.svd(v*weight[...,None],full_matrices=False)
        full_rank = s[:,-1] > 1e-12*s[:,0]
        inverse = 1/jnp.where(s>1e-12*s[:,:1],s,jnp.inf)
        c = (jnp.swapaxes(vh,-1,-2)*inverse[:,None,:]) @ jnp.swapaxes(u,-1,-2)
        c *= weight[:,None,:]
        error = jnp.max(jnp.abs(c@v-jnp.eye(len(POWERS))),axis=(1,2))
        return c,full_rank & (error<=1e-12) & jnp.isfinite(error)
    solve = _compile(coefficients,mesh,1,2)

    def resolve(positions, candidates):
        if not len(positions) or candidates.shape[1]-1 < len(POWERS):
            return positions
        rejected = []
        for start in range(0,len(positions),512):
            subset = positions[start:start+512]
            ids = candidates[start:start+512]
            count = len(subset)
            capacity = devices*_power_capacity((count+devices-1)//devices)
            rows = np.pad(np.arange(count),(0,capacity-count),mode='edge')
            result,ok = solve(_placed(fit.xy[ids[rows]],mesh))
            result,ok = np.asarray(result)[:count],np.asarray(ok)[:count]
            for i in np.flatnonzero(ok):
                fit.fits[divmod(int(owners[subset[i]]),fit.P)] = (ids[i],result[i])
            rejected.extend(subset[~ok])
        return np.asarray(rejected, dtype=np.int64)

    pending = np.arange(len(owners))
    for width in fit.widths:
        if not len(pending):
            break
        selected = np.stack([near[nodes[i]][:width] for i in pending])
        pending = resolve(pending,selected)
    if len(pending):
        raise ValueError(("No full-rank cubic support",int(owners[pending[0]])))
    lookup = [divmod(int(owner),fit.P) for owner in owners]
    def diverse(ids):
        return len(np.unique(fit.level[ids]))>=3
    pending = np.asarray([i for i,k in enumerate(lookup) if not diverse(fit.fits[k][0])],np.int64)
    for width in fit.expand_widths:
        if not len(pending):
            break
        candidates = np.stack([near[nodes[i]][:width] for i in pending])
        eligible = np.asarray([diverse(ids) for ids in candidates])
        rejected = resolve(pending[eligible],candidates[eligible])
        pending = np.concatenate((pending[~eligible],rejected))
    if len(pending):
        raise ValueError(("No radial-diverse cubic support",int(owners[pending[0]])))
    ring = np.asarray([i for i,k in enumerate(lookup) if len(fit.fits[k][0])>25
                       and k not in fit.trace_owners and fit.ring[k[1]]>=0],np.int64)
    if len(ring):
        replacements = np.stack([fit.block_support(*lookup[i])[0] for i in ring])
        if len(resolve(ring,replacements)):
            raise ValueError("Block fit rank or exactness failure")
