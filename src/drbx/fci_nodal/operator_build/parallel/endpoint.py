"""Mapped SBP gradient, its wall trace, and the cut-segment electron heat form."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from ...evaluators.magnetic_field import unit_field_divergence
from ...operators.nodal.nodal_layout import wall_points
from ...operators.nodal.sbp_operators import radial_block


def quadrature_points(layout, planes=slice(None)):
    centers = wall_points(layout, layout.walls[0], planes=planes).reshape(-1, 3)
    dt = 2*np.pi/layout.blocks[-1].N
    offsets = (np.arange(4) + .5)/4 - .5
    theta, eta = np.meshgrid(dt*offsets, layout.deta*offsets)
    delta = np.column_stack((np.zeros(16), theta.ravel(), eta.ravel()))
    return (centers[:, None, :] + delta).reshape(-1, 3)


def _periodic_cubic(x, size):
    base = np.floor(x).astype(int)[:, None] + np.arange(-1, 3)
    weights = np.ones(base.shape)
    for j in range(4):
        for k in range(4):
            if j != k:
                weights[:, j] *= (x-base[:, k])/(j-k)
    return base % size, weights


def surface_trace(layout, points):
    ring = layout.blocks[-1]
    theta, tw = _periodic_cubic((points[:, 1]-ring.delta)*ring.N/(2*np.pi), ring.N)
    eta, ew = _periodic_cubic(points[:, 2]/layout.deta-.5, layout.n_eta)
    indices = (eta[:, :, None]*ring.N + theta[:, None, :]).reshape(len(points), 16)
    values = (ew[:, :, None]*tw[:, None, :]).reshape(len(points), 16)
    angular = sparse.csr_matrix((values.ravel(), indices.ravel(), np.arange(len(points)+1)*16),
                                shape=(len(points), layout.n_eta*ring.N))
    radial = radial_block(ring.m, 'sbp_cubic_trace').tR
    trace = sparse.hstack((sparse.csr_matrix((ring.N, layout.P-ring.n_nodes)),
                           sparse.kron(radial[None, :], sparse.eye(ring.N))))
    return (angular @ sparse.kron(sparse.eye(layout.n_eta), trace, format='csr')).tocsr()


def segment_trace(layout, points):
    """Trilinear endpoint interpolation with linear radial extrapolation at the wall."""
    ring = layout.blocks[-1]
    depth = (1-points[:, 0])/ring.du - .5
    radial = np.clip(np.floor(depth).astype(int), 0, ring.m-2)
    theta = (points[:, 1]-ring.delta)*ring.N/(2*np.pi)
    eta = points[:, 2]/layout.deta-.5
    pol, tor = np.floor(theta).astype(int), np.floor(eta).astype(int)
    a, b, c = depth-radial, theta-pol, eta-tor
    cols, weights = [], []
    for e in range(2):
        for r in range(2):
            for t in range(2):
                cols.append((tor+e)%layout.n_eta*layout.P + layout.P
                            - (radial+r+1)*ring.N + (pol+t)%ring.N)
                weights.append((c if e else 1-c)*(a if r else 1-a)*(b if t else 1-b))
    return sparse.csr_matrix((np.stack(weights,1).ravel(), np.stack(cols,1).ravel(),
                              np.arange(len(points)+1)*8), shape=(len(points),layout.n_eta*layout.P))


def endpoint_forms(layout, hits, trace, leg, flux, ratio, points, weight):
    """Transfer signed wall data and positive quadrature measures to same-sign endpoints."""
    xy = layout.node_u[:,None]*np.column_stack((np.cos(layout.node_theta),np.sin(layout.node_theta)))
    foot_xy = trace @ np.tile(xy,(layout.n_eta,1))
    planes = np.repeat(np.arange(len(hits)),np.diff(trace.indptr))
    if len(hits) and np.any(np.diff(trace.indptr)==0):
        raise ValueError("Empty traced foot stencil")
    if np.any(~np.isfinite(leg)) or np.any(leg == 0):
        raise ValueError("Traced wall lengths must be finite and nonzero")
    launch = trace.indices[trace.indptr[:-1]]//layout.P
    if np.any(trace.indices//layout.P != launch[planes]):
        raise ValueError("A traced foot must lie on one launch plane")
    foot = np.column_stack((np.linalg.norm(foot_xy,axis=1),np.arctan2(foot_xy[:,1],foot_xy[:,0]),
                            (launch+.5)*layout.deta))
    difference = segment_trace(layout,hits)-segment_trace(layout,foot)
    rows,cols,values = [],[],[]
    closest = np.empty(len(hits),int)
    for sign in (-1,1):
        site = np.flatnonzero(weight*sign>0)
        hit = np.flatnonzero(leg*sign>0)
        if not len(site) and not len(hit):
            continue
        if not len(site) or not len(hit):
            raise ValueError("Wall quadrature and traced endpoints disagree on flux sign")
        ends = hits[hit,1:]%(2*np.pi)
        sites = points[site,1:]%(2*np.pi)
        k = min(len(hit),4)
        dist, index = cKDTree(ends,boxsize=2*np.pi).query(sites,k=np.arange(1,k+1))
        weights = 1/np.maximum(dist,1e-10)**2
        weights /= weights.sum(axis=1,keepdims=True)
        rows.append(hit[index].ravel())
        cols.append(np.repeat(site,k))
        values.append(weights.ravel())
        closest[hit] = site[cKDTree(sites,boxsize=2*np.pi).query(ends)[1]]
    transfer = sparse.csr_matrix((len(hits),len(points)))
    if rows:
        transfer = sparse.csr_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                                     shape=transfer.shape)
    heat_weight = transfer @ abs(weight)
    cut = difference.T @ difference.multiply((heat_weight/abs(leg))[:,None])
    # Runtime multiplies a prescribed surface flux by its signed measure before lifting.
    lift = transfer.T @ (trace+difference)
    coeff = flux*ratio/abs(leg)
    bridge = sparse.csr_matrix((coeff,(closest,np.arange(len(hits)))),shape=(len(points),len(hits)))
    return cut.tocsr(), lift.tocsr(), (bridge@trace).tocsr(), np.bincount(closest,weights=coeff,minlength=len(points))


def mapped_gradient(layout, h, jac, direction, divb, trace, weights):
    """Weak mapped derivative with centered interface traces and geometric flux balance."""
    core, ring = layout.blocks
    n, E, P = ring.N, layout.n_eta, layout.P
    I = sparse.eye(n)
    radial = radial_block(ring.m,'sbp_cubic_trace')
    dr = sparse.block_diag((core.D1,sparse.kron(radial.D_unit/ring.du,I)),format='csr')
    dt = sparse.block_diag((core.D2,sparse.kron(sparse.eye(ring.m),ring.Dth)),format='csr')
    tc = sparse.hstack((core.Rx,sparse.csr_matrix((n,ring.n_nodes))),format='csr')
    tr = sparse.hstack((sparse.csr_matrix((n,core.n_nodes)),sparse.kron(radial.tL[None,:],I)),format='csr')
    b = direction.reshape(E,P,3).copy()
    u,theta = core.u,core.theta
    bu,bt = b[:,:core.n_nodes,0].copy(), b[:,:core.n_nodes,1].copy()
    b[:,:core.n_nodes,0] = bu*np.cos(theta)-u*np.sin(theta)*bt
    b[:,:core.n_nodes,1] = bu*np.sin(theta)+u*np.cos(theta)*bt
    ht = 2*np.pi/n
    blocks = []
    for p in range(E):
        j = jac[p]
        vc = core.R_c*(np.cos(core.theta_g)*(tc@(j*b[p,:,0]))+np.sin(core.theta_g)*(tc@(j*b[p,:,1])))
        vr = tr@(j*b[p,:,0])
        sat = (tc.T@sparse.diags(vc)+tr.T@sparse.diags(vr))@(tr-tc)
        blocks.append(sparse.diags(h[p]*b[p,:,0])@dr + sparse.diags(h[p]*b[p,:,1])@dt
                      + (.5*layout.deta*ht)*sat)
    D = sparse.block_diag(blocks,format='csr')
    eta = sum(s*np.roll(np.eye(E),k,axis=1) for k,s in [(-2,1),(-1,-8),(1,8),(2,-1)])
    D += sparse.diags((h*b[:,:,2]).ravel())@sparse.kron(eta/(12*layout.deta),sparse.eye(P),format='csr')
    # Column sums of the gradient and surface term must reproduce div(b).
    gap = h*divb.reshape(E,P) + np.asarray(D.sum(axis=0)).reshape(E,P) - (trace.T@weights).reshape(E,P)
    ids = np.arange(ring.n_nodes).reshape(ring.m,n)
    src = np.r_[ids.ravel(),ids[:-1].ravel()]
    dst = np.r_[np.roll(ids,-1,axis=1).ravel(),ids[1:].ravel()]
    edges = np.arange(len(src))
    xy = ring.u[:,None]*np.column_stack((np.cos(ring.theta),np.sin(ring.theta)))
    conductance = 1/np.sum((xy[src]-xy[dst])**2,axis=1)
    incidence = sparse.csr_matrix((np.r_[-np.ones(len(src)),np.ones(len(src))],
                                  (np.r_[src,dst],np.tile(edges,2))),shape=(ring.n_nodes,len(src)))
    solve = factorized((incidence@sparse.diags(conductance)@incidence.T)[:-1,:-1].tocsc())
    outer = slice(core.n_nodes,None)
    volume = h[:,outer]
    # Correct the zero-mean ring defect by a weighted graph Laplacian per plane.
    plane_mean = gap[:,outer].sum(1)/volume.sum(1)
    remainder = volume*plane_mean[:,None]
    avg = .5*abs(incidence)
    corrections = []
    for p in range(E):
        potential = np.r_[solve((gap[p,outer]-remainder[p])[:-1]),0.]
        flow = conductance*(incidence.T@potential)
        corrections.extend((sparse.csr_matrix((core.n_nodes,core.n_nodes)),-avg@sparse.diags(flow)@incidence.T))
    D += sparse.block_diag(corrections,format='csr')
    # Transfer the remaining defect between adjacent periodic planes.
    remainder -= volume*(remainder.sum(0)/volume.sum(0))
    flow = -np.cumsum(remainder,axis=0)
    value = (.5*(flow-flow.mean(0))).ravel()
    i = np.arange(E*P).reshape(E,P)[:,outer]
    j = np.roll(i,-1,axis=0).ravel()
    i = i.ravel()
    return (D+sparse.csr_matrix((np.r_[value,-value,value,-value],
                                 (np.r_[i,i,j,j],np.r_[i,j,i,j])),shape=D.shape)).tocsr()


def write_endpoint(writer, layout, edges, owners, perp, evaluator, budget):
    from ...case._limiter_layout import write_limiter
    from ...operators.nodal.nodal_layout import node_points
    from ...operators.parallel.case_sparse import path, write_matrix
    from .row_csr import RowCSR

    P, E = layout.P, layout.n_eta
    cuts = np.asarray(edges)*P
    sites = quadrature_points(layout)
    site_cuts = np.asarray(edges)*(len(sites)//E)
    hits = np.concatenate([np.asarray(q["endpoint_hits"]) for q in owners])
    def field(key):
        chunks = [np.asarray(x) for q in owners for x in q["wall_fields"][key]]
        return np.concatenate(chunks) if chunks else np.empty(0)
    # The surface interpolation has at most 16 angular x 4 radial entries per row.
    budget.require(64*len(sites)*48 + len(hits)*4096 + E*P*(layout.blocks[0].n_nodes+128)*36,
                   "Endpoint gradient and surface transfers")
    weights = np.empty(len(sites))
    for first in range(0,len(sites),2048):
        block = slice(first,first+2048)
        B, magnitude, jacobian, _ = evaluator(sites[block])
        weights[block] = np.linalg.det(jacobian)*B[:,0]/magnitude
    weights *= (2*np.pi/layout.blocks[-1].N)*layout.deta/16
    def csr(q):
        R = q["Rwall"]
        return R.slice_rows(0,R.shape[0]) if hasattr(R,"slice_rows") else R
    trace = sparse.vstack([csr(q) for q in owners],format='csr')
    surface = surface_trace(layout,sites)
    cut, heat_lift, bridge, aw = endpoint_forms(layout,hits,trace,field("leg"),field("flux"),
                                                field("area_ratio"),sites,weights)
    points = node_points(layout).reshape(-1,3)
    direction = np.empty_like(points)
    divb = np.empty(len(points))
    for first in range(0,len(points),2048):
        block = slice(first,first+2048)
        md = evaluator.derivatives(points[block])
        direction[block] = md['b']
        divb[block] = unit_field_divergence(md)
    jac = np.concatenate([np.asarray(perp.read(i,leaves=('jac',))['jac']) for i in range(len(owners))])
    nc = layout.blocks[0].n_nodes
    jac[:,:nc] /= layout.node_u[:nc]
    h = jac*layout.wxy*layout.deta
    S = mapped_gradient(layout,h,jac,direction,divb,surface,weights)

    for name, matrix, rows in [('gradient',S,cuts),('trace',surface,site_cuts),
                               ('heat_lift',heat_lift,site_cuts),('traction',bridge,site_cuts)]:
        matrix.eliminate_zeros()
        write_matrix(writer,'endpoint/'+name,[matrix[a:b] for a,b in zip(rows[:-1],rows[1:])],cuts)
    combined = []
    for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        sl = slice(site_cuts[i],site_cuts[i+1])
        writer.write(path(i,'endpoint/weight'),weights[sl])
        writer.write(path(i,'endpoint/traction_weight'),aw[sl])
        native = owners[i]['K_N']
        windows = native.windows() if hasattr(native,'windows') else [(0,b-a,native)]
        blocks = []
        for lo,hi,K in windows:
            block = K+cut[a+lo:a+hi]
            block.eliminate_zeros()
            blocks.append(block)
        combined.append(RowCSR.from_blocks(E*P,blocks))
    write_matrix(writer,'endpoint/heat',combined,cuts)
    write_limiter(writer,combined,cuts,budget,group='electron_limiter')
