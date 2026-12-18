"""Conservative algebraic flux correction on the active stiffness of each scalar."""
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp


from .limiter_extrema import csr_extrema, interval_extrema


@dataclass(frozen=True)
class OwnerLimiterGraph:
    K:object
    row:object  # CSR entry rows, or the inverse row permutation for grouped bounds.
    i:object
    j:object
    v:object
    diag:object
    node_valid:object
    edge_valid:object
    j_nodes:object
    j_edges:object
    interval_tables:object=None
    interval_levels:int=0


jax.tree_util.register_dataclass(OwnerLimiterGraph,data_fields=[k for k in OwnerLimiterGraph.__dataclass_fields__ if k != 'interval_levels'],
                                 meta_fields=['interval_levels'])


def build_owner_limiter_graph(mesh,nodes,K_rows,edges,diagonal):
    """Edges are (canonical edge ID, i ID, j ID, value), each stored at i."""
    from ..operators.parallel.owner_products import LocalLayout
    from ..operators.parallel.owner_routes import locate, owner_array, pack_owner_csr, pack_requests
    K_rows={p:A.copy() for p,A in K_rows.items()}
    for A in K_rows.values():
        A.eliminate_zeros()
        A.sort_indices()
    K=pack_owner_csr(mesh,nodes,nodes,K_rows)
    cap=max(1,max(len(edge[0]) for edge in edges.values()))
    edge_ids={p:np.pad(edge[0],(0,cap-len(edge[0])),constant_values=-1)
              for p,edge in edges.items()}
    edge_layout=LocalLayout(sum(len(edge[0]) for edge in edges.values()),cap,mesh.size,edge_ids)
    left={};weights={};valid={};receivers={p:[] for p in edges};other={}
    for p,(ordinal,i,j,v) in edges.items():
        src,local=locate(nodes,i);dst,target=locate(nodes,j)
        if np.any(src!=p) or np.any(i>=j) or np.any(ordinal[1:]<=ordinal[:-1]):
            raise ValueError('AFC edges must be canonical, ascending and stored at i')
        left[p]=np.pad(local,(0,cap-len(local)),constant_values=nodes.cap)
        weights[p]=np.pad(v,(0,cap-len(v)))
        valid[p]=np.arange(cap)<len(v)
        other[p]=j
        for peer in np.unique(dst):
            take=dst==peer
            receivers[int(peer)].append((ordinal[take],target[take]))
    routing={};right={}
    for p,items in receivers.items():
        ids=np.concatenate([a for a,_ in items]) if items else np.empty(0,np.int64)
        loc=np.concatenate([b for _,b in items]) if items else np.empty(0,np.int32)
        perm=np.argsort(ids,kind='stable');routing[p]=ids[perm];right[p]=loc[perm]
    end_cap=max(1,max(map(len,routing.values())))
    for p,j in right.items():
        right[p]=np.pad(j,(0,end_cap-len(j)),constant_values=nodes.cap)
    tasks=pack_requests(mesh,nodes,other,cap)
    reverse=pack_requests(mesh,edge_layout,routing,end_cap)
    row={}
    for p,A in K_rows.items():
        r=np.repeat(np.arange(A.shape[0],dtype=np.int32),np.diff(A.indptr))
        row[p]=np.pad(r,(0,K.arrays[0].shape[1]-len(r)),constant_values=nodes.cap)
    return OwnerLimiterGraph(K,owner_array(mesh,row,packed=True),owner_array(mesh,left,packed=True),
                      owner_array(mesh,right,packed=True),owner_array(mesh,weights,packed=True),
                      nodes.put(diagonal,mesh),owner_array(mesh,{p:x>=0 for p,x in nodes.ids_by_owner.items()}),
                      owner_array(mesh,valid,packed=True),tasks,reverse)


def _ratios(u, high, diagonal, mn, mx, plus, minus):
    low = high - (plus + minus)

    def ratio(bound, budget, active):
        allowed = diagonal * (bound - u) - low
        return jnp.where(active, jnp.clip(allowed / jnp.where(active, budget, 1.), 0., 1.), 1.)

    return ratio(mx, plus, plus > 0), ratio(mn, minus, minus < 0)


def _alpha(f, pi, mi, pj, mj):
    return jnp.where(f > 0, jnp.minimum(pi, mj), jnp.where(f < 0, jnp.minimum(mi, pj), 1.))


def pack_shared_edges(common, heat, nodes, device):
    """Split sorted local edges into exact matches and two sets of exceptions."""
    def keys(edges):
        i, j, _ = edges
        return i.astype(np.int64) * nodes + j

    x, y = keys(common), keys(heat)
    if not len(x) or not len(y) or np.any(x[1:] <= x[:-1]) or np.any(y[1:] <= y[:-1]):
        return None
    pos = np.minimum(np.searchsorted(x, y), len(x) - 1)
    same = (x[pos] == y) & (common[2][pos] == heat[2])
    # Avoid a masked three-field pass when exceptions outnumber shared edges.
    if len(x) + len(y) > 3 * same.sum():
        return None
    rest = np.ones(len(x), dtype=bool)
    rest[pos[same]] = False

    def select(edges, mask):
        return tuple(jax.device_put(a[mask], device) for a in edges)

    return select(heat, same), select(common, rest), select(heat, ~same)


def _shared_diffusion(graph, heat, edges, u, chi, mass, stiffness):
    """Single-owner traversal with independent field bounds and conservative returns."""
    def bounds(g, x):
        col, ptr = g.K.arrays[1][0], g.K.arrays[2][0]
        if g.interval_levels:
            return interval_extrema(x, x, g.row[0], g.interval_tables, ptr, col, g.interval_levels)
        return csr_extrema(x, x, g.row[0], col)

    mn, mx = (jnp.column_stack((a[:, 0], b[:, 0], a[:, 1]))
              for a, b in zip(bounds(graph, u[:, [0, 2]]), bounds(heat, u[:, 1:2])))
    diagonal = jnp.column_stack((graph.diag, heat.diag, graph.diag))
    masks = (1., jnp.array([1., 0., 1.]), jnp.array([0., 1., 0.]))
    fluxes = [v[:, None] * chi * mask * (u[i] - u[j]) for (i, j, v), mask in zip(edges, masks)]

    def signed(f):
        return jnp.concatenate((jnp.maximum(f, 0.), jnp.minimum(f, 0.)), axis=1)

    def scatter(i, j, left, right):
        result = jnp.zeros((len(u), left.shape[1]), dtype=left.dtype)
        return result.at[i].add(left, indices_are_sorted=True).at[j].add(right)

    sums = sum(scatter(i, j, signed(f), signed(-f)) for (i, j, _), f in zip(edges, fluxes))
    high = -stiffness * chi
    rp, rm = _ratios(u, high, diagonal * chi, mn, mx, *jnp.split(sums, 2, axis=1))
    correction = jnp.zeros_like(u)
    count = 0
    least = jnp.ones(3, u.dtype)
    for (i, j, _), f in zip(edges, fluxes):
        alpha = _alpha(f, rp[i], rm[i], rp[j], rm[j])
        rejected = (1 - alpha) * f
        correction += scatter(i, j, -rejected, rejected)
        alpha = jax.lax.stop_gradient(alpha)
        count += jnp.sum(alpha < 1., axis=0)
        least = jnp.minimum(least, jnp.min(alpha, axis=0, initial=1.))
    common_count, heat_count = graph.i.shape[1], heat.i.shape[1]
    total = jnp.array([common_count, heat_count, common_count])
    return (high + correction) / mass[:, None], dict(
        fraction_limited=count / total, alpha_min=least,
        wrong_sign_pairs=total[0], electron_wrong_sign_pairs=total[1])


def owner_action(graph,u,chi,mass,*,stiffness=None):
    """Same limiter budgets, with i and j scatter phases in canonical edge order."""
    from ..operators.parallel.owner_routes import take_requests
    from ..operators.parallel.owner_sparse import _expand
    from jax.sharding import PartitionSpec as P
    mesh=graph.K.mesh
    scalar=u.ndim==1
    if scalar:
        u=u[:,None]
    chi=jnp.asarray(chi).reshape(1,-1)
    if stiffness is None:
        stiffness = graph.K @ u
    high = -stiffness * chi

    def flux(row,col,send,perm,i,v,u,uj,chi,slots,ptr):
        idx=_expand(u,send,graph.K.delta,mesh)[perm[0]]
        if graph.interval_levels:
            mn, mx = interval_extrema(u, idx, row[0], slots, ptr[0], col[0], graph.interval_levels)
        else:
            mn, mx = csr_extrema(u, idx, row[0], col[0])
        f=v[0,:,None]*chi*(u[i[0]]-uj)
        return mn,mx,f
    def mapped(fn,inputs,output):
        return jax.shard_map(fn,mesh=mesh,in_specs=inputs,out_specs=output,check_vma=False)
    spec=P('records')
    mn,mx,f=mapped(flux,(spec,)*8+(P(),P() if graph.interval_levels else None,spec),(spec,)*3)(
        graph.row,graph.K.arrays[1],graph.K.arrays[6],graph.K.arrays[8],
        graph.i,graph.v,u,take_requests(mesh,graph.j_nodes,u),chi,graph.interval_tables,graph.K.arrays[2])
    fj=take_requests(mesh,graph.j_edges,f)

    def budgets(i,j,u,high,diag,mn,mx,f,fj,chi):
        i,j=i[0],j[0]
        plus=jnp.zeros_like(u).at[i].add(jnp.maximum(f,0.),mode='drop').at[j].add(jnp.maximum(-fj,0.),mode='drop')
        minus=jnp.zeros_like(u).at[i].add(jnp.minimum(f,0.),mode='drop').at[j].add(jnp.minimum(-fj,0.),mode='drop')
        return _ratios(u, high, chi*diag[:, None], mn, mx, plus, minus)
    rp,rm=mapped(budgets,(spec,)*9+(P(),),(spec,spec))(
        graph.i,graph.j,u,high,graph.diag,mn,mx,f,fj,chi)
    other=take_requests(mesh,graph.j_nodes,jnp.stack((rp,rm),axis=1))
    def limit(i,u,rp,rm,other,f):
        del u
        return _alpha(f, rp[i[0]], rm[i[0]], other[:, 0], other[:, 1])
    alpha=mapped(limit,(spec,)*6,spec)(graph.i,u,rp,rm,other,f)
    rejected=(1-alpha)*f

    def finish(i,j,u,rejected,received,alpha,valid):
        correction=jnp.zeros_like(u).at[i[0]].add(-rejected,mode='drop').at[j[0]].add(received,mode='drop')
        # Diagnostics only: pmin has no JVP rule, so keep them out of jax.jvp/grad through the RHS.
        alpha=jax.lax.stop_gradient(alpha)
        count=jnp.concatenate((jnp.sum((alpha<1.)&valid[0,:,None],axis=0),jnp.sum(valid[0])[None]))
        counts=jax.lax.all_gather(count,'records')
        sums=jax.lax.fori_loop(0,mesh.size,lambda p,s:s+counts[p],jnp.zeros_like(count))
        stats=dict(fraction_limited=sums[:-1]/jnp.maximum(1,sums[-1]),alpha_min=jax.lax.pmin(jnp.min(alpha,axis=0),'records'),
                   wrong_sign_pairs=sums[-1])
        return correction,stats
    correction,stats=mapped(finish,(spec,)*7,(spec,P()))(
        graph.i,graph.j,u,rejected,take_requests(mesh,graph.j_edges,rejected),alpha,graph.edge_valid)
    result=(high+correction)/mass[:,None]
    return (result[:,0] if scalar else result),correction,stats


def owner_positivity_bound(graph,mass,chi):
    """Device-valued form of stepper.positivity_bound."""
    from jax.sharding import PartitionSpec as P
    def reduce(diag,mass,valid):
        return jax.lax.pmax(jnp.max(jnp.where(valid,diag/mass,-jnp.inf)),'records')
    rate=jax.shard_map(reduce,mesh=graph.K.mesh,in_specs=(P('records'),)*3,out_specs=P(),
                      check_vma=False)(graph.diag,mass,graph.node_valid)
    bounds=1/(rate*jnp.asarray(chi)[:3])
    return dict(low_diagonal_over_Hp_max=rate,bounds_n_Te_Ti=bounds,minimum=jnp.min(bounds))


def scalar_diffusion(graph, electron_graph, state, chi, mass, *, common_stiffness=None,
                     heat_stiffness=None, shared_edges=None):
    """Apply limited density, electron heat and ion heat diffusion in field order."""
    if shared_edges is not None and common_stiffness is not None and heat_stiffness is not None:
        stiffness = jnp.column_stack((common_stiffness[:, 0], heat_stiffness[:, 0], common_stiffness[:, 1]))
        return _shared_diffusion(graph, electron_graph, shared_edges, state[:, :3], chi[:3], mass, stiffness)
    ni = jnp.array([0, 2])
    other, _, common = owner_action(graph, state[:, ni], chi[ni], mass, stiffness=common_stiffness)
    heat, _, electron = owner_action(electron_graph, state[:, 1:2], chi[1:2], mass, stiffness=heat_stiffness)

    def ordered(key):
        return jnp.stack((common[key][0], electron[key][0], common[key][1]))

    return jnp.column_stack((other[:, 0], heat[:, 0], other[:, 1])), dict(
        fraction_limited=ordered("fraction_limited"),
        alpha_min=ordered("alpha_min"),
        wrong_sign_pairs=common["wrong_sign_pairs"],
        electron_wrong_sign_pairs=electron["wrong_sign_pairs"],
    )
