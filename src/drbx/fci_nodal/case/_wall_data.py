"""Write compact operator groups from the completed parallel and perpendicular geometry."""

from dataclasses import replace

import numpy as np
from scipy import sparse

from ..operators.parallel.case_sparse import finish_matrix, path, write_ids, write_matrix, write_matrix_windows, write_stencils


# Locked coefficients used by the coupled loader and gathered wall producer.
CHI = np.array([.01, 400., 11., 5.6, 180., .06])
D = np.array([1., 1.2, 1.4, 0., 0., .8]) * 1e-5


def _canonical_columns(matrix, planes, width, total):
    matrix = matrix.tocsr()
    indices = planes[matrix.indices // width] * width + matrix.indices % width
    return sparse.csr_matrix((matrix.data, indices, matrix.indptr),
                             shape=(matrix.shape[0], total*width))


def _wall_map_window(layout, a, b, extended, aee_face, tau, tau_w):
    from ..operators.perp import sbp_owner as owner_sbp
    from ..operators.nodal.sbp_laplacian_plan import LaplacianMetric
    from ..operators.nodal.sbp_laplacian_assembly import LaplacianAssembly

    E, P = layout.n_eta, layout.P
    width = owner_sbp.F_HALO
    metric_width = owner_sbp.PLAN_HALO
    planes = np.arange(a-width, b+width) % E
    aee = np.zeros((len(planes), P), dtype=np.float64)
    aee[width-metric_width:len(planes)-(width-metric_width)] = aee_face
    if len(planes) >= E:
        # Use canonical order on a fully covered ring, including its sparse
        # accumulation order. Only the owned rows are retained.
        planes, indices = np.unique(planes, return_index=True)
        extended = {key: v[indices] for key, v in extended.items()}
        wanted = np.arange(a-metric_width,b+metric_width) % E
        aee = np.zeros((E,P), dtype=np.float64)
        aee[wanted] = aee_face
        owned = np.arange(a,b)
    else:
        owned = np.arange(width, width+b-a)
    lap = owner_sbp._laplacian_window(
        replace(layout, n_eta=len(planes)),
        LaplacianMetric(extended["A"], extended["jac"], extended["ginv_u"]),
        aee, tau, tau_w,
    )
    # The full Neumann matrix uses the face metric directly. Ge_diag is only
    # used by assembly of in-plane factors.
    shared = dict(A=lap.A, auu=lap.auu_f, att=lap.att_h, aee=lap.aee_h,
                  c_core=1., c_wall=1., s_in=1., s_wall=1., Ge_diag=None)
    asm = LaplacianAssembly(lap, shared=shared)
    N = asm.st.N
    nodes = (owned[:,None]*P+np.arange(P)).ravel()
    walls = (owned[:,None]*N+np.arange(N)).ravel()
    T = asm.Tw[walls][:, nodes].tocsr()
    K = _canonical_columns(asm.matrix("neumann", mode="conormal")[nodes], planes, P, E)
    return T, K, float(asm.Om[0])


def _wall_maps(p, owner, layout, sbp, budget, retained):
    from ..operators.perp.sbp_laplacian_apply import F_HALO, PLAN_HALO

    begin, end = p.edges[owner:owner + 2]
    budget.require((end - begin + 2 * F_HALO) * layout.P * 13 * 8,
                   "Wall metric halo", retained=retained)
    metric = p.read(owner, halo=F_HALO, leaves=("A", "jac", "ginv_u"))
    trace, stiffness = [], []
    held = retained + sum(array.nbytes for array in metric.values())
    a = begin
    while a < end:
        room = min(budget.limit - held, budget.remaining("Wall stiffness windows"))
        count = end - a
        while count > 1 and _wall_workspace(layout, count) > room:
            count -= 1
        budget.require(_wall_workspace(layout, count), "Wall stiffness window", retained=held)
        start = a - begin
        extended = {name:array[start:start + count + 2 * F_HALO] for name, array in metric.items()}
        faces = sbp.aee_h[start:start + count + 2 * PLAN_HALO]
        T, K, measure = _wall_map_window(layout, a, a + count, extended, faces, sbp.tau, sbp.tau_w)
        trace.append(T)
        stiffness.append(K)
        held += _csr_bytes(T) + _csr_bytes(K)
        a += count
    if len(trace) > 1:
        budget.require(3 * sum(_csr_bytes(T) for T in trace), "Wall trace blocks", retained=held)
        T = sparse.block_diag(trace, format="csr")
    return T, stiffness, measure


def _wall_rows(p, owner, layout, magnetic, sbp, budget, retained):
    import jax.numpy as jnp

    from ..operators.perp.sbp_curvature import curvature_flux
    from ..operators.perp.sbp_ops import flux_trace, trace
    from ..operators.nodal.nodal_plan import build_nodal_plan

    T,stiffness,Om = _wall_maps(p, owner, layout, sbp, budget, retained)
    E, P = layout.n_eta, layout.P
    a, b = p.edges[owner:owner+2]
    budget.require(16 * P**2 + 512 * (b - a) * P, "Wall traces and metrics",
                   retained=retained + _csr_bytes(T) + sum(_csr_bytes(K) for K in stiffness))
    plan = build_nodal_plan(replace(layout, n_eta=b-a), sbp.nodal)
    blk,side,sgn,N = plan.structure.walls[0]
    tc = np.asarray(trace(plan, blk, side, jnp.broadcast_to(jnp.eye(P)[None], (1,P,P))))[0]
    Tc = sparse.block_diag([sparse.csr_matrix(tc)]*(b-a), format="csr")
    cf = curvature_flux(plan)
    cf = np.asarray(flux_trace(plan, blk, side, cf[...,0], cf[...,1])).ravel()*sgn
    H = (np.asarray(plan.Hp)*layout.deta).ravel()
    ref = p.read(owner, leaves=("wall_J", "wall_ginv_u"))
    root = np.sqrt(ref["wall_ginv_u"][...,0]).ravel()
    wm = np.array([2.,1.5,1.5])
    A = np.array([[4,2,2],[8/3,14/3,4/3],[8/3,4/3,-2.]])
    ev,V = np.linalg.eigh(np.sqrt(wm)[:,None]*A/np.sqrt(wm)[None,:])
    V = V/np.sqrt(wm)[:,None]
    Ap = np.einsum("ij,hj,kj,k->hik", V, np.maximum(cf[:,None]*ev,0), V, wm)
    Ap *= np.array([True,False,True])[None,:,None]
    rows = dict(Js=ref["wall_J"].ravel()*root, curvature_flux=cf,
                hw=T@sbp.nodal.h.reshape(-1,3), bn=(T@magnetic["b"][:,0])/root,
                trace_gram=np.asarray(T.multiply(T).sum(1)).ravel(),
                mass_trace_gram=np.asarray(T.multiply(T)@(1/H)).ravel(),
                A0plus=Ap)
    def canonical(A, start, cols):
        A = A.tocsr()
        return sparse.csr_matrix((A.data,A.indices+start,A.indptr),shape=(A.shape[0],cols))
    matrices = dict(T=canonical(T,a*P,E*P), Tc=canonical(Tc,a*P,E*P))
    return rows, matrices, stiffness, Om


def _csr_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _wall_workspace(layout, owner_planes):
    # The conormal assembly adds CSR products of radial/angular derivative pairs,
    # their eta cross terms, and the dense core interpolation. The extra planes
    # are the periodic closure used by _wall_maps.
    core, ring = layout.blocks
    nc, m, n = core.n_nodes, ring.m, ring.N
    window = min(layout.n_eta, owner_planes + 8)
    inplane = 13 * m * n * n + 2 * nc * m * n + nc * nc
    across_eta = 8 * (m * n * (n + 6) + nc * nc)
    # Include the matrix sum, next product and sparse remapping temporaries.
    return 48 * window * (inplane + across_eta) + 384 * window * layout.P + 16 * layout.P**2


def _sparse_route_workspace(matrices, cuts):
    if len(matrices) == 1:
        return 0
    # The receiver mask is one boolean per canonical node. The accumulated
    # requests hold each peer's canonical column at most once per receiver.
    return cuts[-1] * (1 + 12 * len(matrices))


def _route_capacity(cuts, requests):
    """Bound padded route shapes from peer demand without creating a global edge map."""
    parts = len(requests)
    width = 0
    deltas = set()
    for owner, ids in requests.items():
        if not len(ids) or (ids.min() >= cuts[owner] and ids.max() < cuts[owner + 1]):
            continue
        counts = np.zeros(parts, dtype=np.int64)
        for lo in range(0, len(ids), 65536):
            peers = np.searchsorted(cuts[1:], ids[lo:lo + 65536], side="right")
            counts += np.bincount(peers, minlength=parts)
        counts[owner] = 0
        for peer in np.flatnonzero(counts):
            deltas.add((owner - int(peer)) % parts)
            width = max(width, min(int(counts[peer]), int(cuts[peer + 1] - cuts[peer])))
    return parts * len(deltas) * width


def _limiter(writer, matrices, edges, budget):
    """Reference positive off-diagonal stiffness entries without copying their weights."""
    from types import SimpleNamespace
    from ..operators.parallel.owner_products import LocalLayout
    from ..operators.parallel.owner_routes import request_layout
    parts = len(matrices)
    ids, targets, entries, diagonal = {}, {}, {}, {}
    reverse = {p:[] for p in range(parts)}
    right = {p:[] for p in range(parts)}
    prefix = 0
    for p, A in enumerate(matrices):
        a,b = edges[p:p+2]
        # CSR row expansion, selected entry ordinals and owner destinations coexist.
        budget.require(48 * A.nnz + 16 * (b - a), "Limiter edge extraction",
                       retained=32 * prefix)
        row = np.repeat(np.arange(a,b,dtype=np.int32),np.diff(A.indptr))
        ix = np.flatnonzero((A.indices>row)&(A.data>0)).astype(np.int32)
        j = A.indices[ix]
        diag = A.diagonal(k=int(a)).copy()
        np.add.at(diag,row[ix]-a,A.data[ix])
        entries[p], targets[p], diagonal[p] = ix,j,diag
        ids[p] = np.arange(prefix,prefix+len(j),dtype=np.int32)
        prefix += len(j)
        dest = np.searchsorted(edges[1:],j,side="right")
        for q in np.unique(dest):
            at = dest==q
            reverse[q].append(ids[p][at])
            right[q].append((j[at]-edges[q]).astype(np.int32))
    del row, dest
    retained = 32 * prefix + 8 * int(edges[-1])
    budget.require(20 * max(map(len, ids.values()), default=0) + 8 * prefix,
                   "Reverse limiter edges", retained=retained)
    counts, ends = [], []
    for p in range(parts):
        reverse[p] = np.concatenate(reverse[p]) if reverse[p] else np.empty(0,np.int32)
        right[p] = np.concatenate(right[p]) if right[p] else np.empty(0,np.int32)
        counts.append(len(ids[p]))
        ends.append(len(right[p]))
        for q,A in enumerate(matrices):
            j = targets[q]
            mask = (j>=edges[p]) & (j<edges[p+1])
            np.add.at(diagonal[p], j[mask]-edges[p], A.data[entries[q][mask]])
        for name, value in (("entries",entries[p]),("right",right[p]),("diagonal",diagonal[p])):
            writer.write(path(p,"limiter/"+name),value)
    meta = dict(edge_capacity=max(1,max(counts)), end_capacity=max(1,max(ends)))
    edge_cuts = np.r_[0, np.cumsum(counts)]
    for name, cuts, requested in (("forward", edges, targets), ("reverse", edge_cuts, reverse)):
        capacity = _route_capacity(cuts, requested)
        if capacity == 0:
            meta[name] = dict(delta=(), width=0)
            continue
        local_slots = parts * int(max(np.diff(cuts)))
        largest = max(map(len, requested.values()), default=0)
        budget.require(5 * capacity + 4 * local_slots + 28 * prefix + 40 * largest,
                       "Limiter exchange routes", retained=retained)
        source = LocalLayout.contiguous(cuts)
        slots,send,valid,delta,width = request_layout(SimpleNamespace(size=parts),source,requested)
        meta[name] = dict(delta=delta,width=width)
        for p in range(parts):
            if delta:
                writer.write(path(p,"limiter/"+name+"/slots"),slots[p])
                for i,d in enumerate(delta):
                    writer.write(path(p,f"limiter/{name}/send_{d}"),send[p][i,valid[p][i]])
        del slots, send, valid, source
    writer.metadata["limiter"] = meta


def _dirichlet_plane(q, plane, owner_begin, width, hits):
    """Return canonical unnormalized K_N + R.T diag(mu * area / length) R rows."""
    global_start = plane * width
    local_start = global_start - owner_begin
    neumann = q["K_N"][local_start:local_start+width]
    if not len(hits):
        return neumann
    trace = q["Rwall"][hits]
    columns = trace.indices - global_start
    if columns.size and (columns.min() < 0 or columns.max() >= width):
        raise ValueError("Dirichlet wall observation crosses its launch plane")
    local = sparse.csr_matrix((trace.data,columns,trace.indptr),shape=(len(hits),width))
    wall = q["wall"][hits]
    coefficient = wall[:,6] * q["area_ratio"][hits] / wall[:,8]
    gram = (local.T @ local.multiply(coefficient[:,None])).tocsr()
    global_gram = sparse.csr_matrix((gram.data,gram.indices+global_start,gram.indptr),shape=neumann.shape)
    return (neumann + global_gram).tocsr()


def _write_dirichlet(writer, parallel, cuts, width, patterns, budget, retained):
    name = "parallel/nodal/dirichlet_stiffness"
    received = {}
    capacity = 0
    for owner,q in enumerate(parallel):
        begin,end = map(int,cuts[owner:owner+2])
        budget.require(16*len(q["wall"]), "Dirichlet wall launch IDs", retained=retained)
        planes = q["wall"][:,0].astype(np.int64) // width
        blocks = []
        used = retained + planes.nbytes
        for plane in range(begin//width,end//width):
            hits = np.flatnonzero(planes==plane)
            # The retained mass factor spans all nonzero wall trace columns on
            # each active plane, so its size bounds the sparse Gram fill there.
            start = plane*width-begin
            active = next((len(ids) for ids,_,_ in q["blocks"] if start<=ids[0]<start+width),0)
            nnz = int(q["K_N"].indptr[start+width]) - int(q["K_N"].indptr[start])
            trace_ptr = q["Rwall"].indptr
            trace_nnz = np.sum(trace_ptr[hits+1].astype(np.int64)-trace_ptr[hits],dtype=np.int64)
            budget.require(40*nnz + 48*(active**2 + int(trace_nnz)) + 48*len(hits),
                           "Dirichlet plane stiffness",retained=used)
            block = _dirichlet_plane(q,plane,begin,width,hits)
            blocks.append(block)
            used += _csr_bytes(block)
        budget.require(12*cuts[-1], "Dirichlet stiffness export",retained=used)
        count = write_matrix_windows(writer,name,owner,blocks,cuts,received,patterns=patterns)
        capacity = max(capacity,count)
        retained += sum(v.nbytes for (receiver,_),v in received.items() if receiver==owner)
        del blocks, block
    finish_matrix(writer,name,cuts,received,capacity)


def write_operators(writer, *, options, layout, edges, parallel, perp, evaluator, memory_budget_bytes=None):
    from .budget import BuildBudget, available_budget

    budget = BuildBudget(available_budget() if memory_budget_bytes is None else memory_budget_bytes)
    retained = 0
    cuts = np.asarray(edges)*layout.P
    wall_matrices = {name:[] for name in ("T","Tc")}
    stiffness_received = {}
    max_stiffness_nnz = 0
    block_sizes = []
    for owner,q in enumerate(parallel):
        def write(key, value):
            writer.write(path(owner,key),value)
        planes = edges[owner + 1] - edges[owner]
        stored_rows = max(q["L"].shape[0], q["R"].shape[0])
        budget.require(4 * stored_rows + 160 * (planes + 4) * layout.P,
                       "Owner metric and stencil buffers", retained=retained)
        metric = perp.read(owner,leaves=("h","jac","B","A","K","ginv_u","points"))
        for key in ("h","jac","B","A","K","ginv_u"):
            write("perpendicular/metric/"+key,metric[key])
        sbp = perp.read_owner_sbp(owner,edges=edges)
        halo = (len(sbp.aee_h)-len(metric["B"]))//2
        write("perpendicular/setup/aee_h",sbp.aee_h[halo:halo+len(metric["B"])])
        write("perpendicular/setup/ge_diag",sbp.ge_diag)
        setup = dict(tau=float(sbp.tau),tau_w=float(sbp.tau_w),rings_per_block=int(sbp.rings_per_block))
        if owner and setup != writer.metadata["perpendicular_setup"]:
            raise ValueError("Global perpendicular penalties differ across owners")
        writer.metadata["perpendicular_setup"] = setup
        for key,ids in (("layout/face_ordinals",q["record_ids"]),("layout/hit_ids",q["wall_ids"]),
                        ("parallel/faces/ids",q["face_ids"])):
            write_ids(writer,path(owner,key),ids)
        for key,raw in (("mass/parallel",q["H"]),("parallel/faces/ell",q["ell"]),("parallel/faces/mu",q["mu"]),
                        ("parallel/wall_hits/flux",q["wall"][:,6]),
                        ("parallel/wall_hits/leg",q["wall"][:,7]*q["wall"][:,8]),
                        ("parallel/wall_hits/area_ratio",q["area_ratio"])):
            write(key,raw)
        sizes = []
        for i,(ids,lu,piv) in enumerate(q["blocks"]):
            sizes.append(len(ids))
            for k,x in (("rows",ids),("lu",lu),("pivots",piv)):
                write(f"parallel/mass_solve/{i}/{k}",x)
        block_sizes.append(sizes)
        for key in ("L","R","K_N"):
            q[key].sum_duplicates()
            q[key].sort_indices()
        q["K_N"].eliminate_zeros()
        write_stencils(writer, owner, {k:q[k] for k in ("L","R")}, budget=budget, retained=retained)
        budget.require(320 * planes * layout.P, "Nodal magnetic sampling", retained=retained)
        field, magnitude, _, _ = evaluator(metric["points"].reshape(-1,3))
        magnetic = {"b": field / magnitude[:,None]}
        rows, matrices, stiffness, Om = _wall_rows(perp,owner,layout,magnetic,sbp,budget,retained)
        budget.require(12 * cuts[-1], "Wall stiffness export",
                       retained=retained + sum(_csr_bytes(K) for K in stiffness))
        nnz = write_matrix_windows(writer, "wall/K", owner, stiffness, cuts, stiffness_received)
        max_stiffness_nnz = max(nnz, max_stiffness_nnz)
        retained += sum(cols.nbytes for (receiver, _), cols in stiffness_received.items() if receiver == owner)
        del stiffness
        for key,value in rows.items():
            write("wall/"+key,value)
        writer.metadata["boundary_measure"] = Om
        for key,A in matrices.items():
            wall_matrices[key].append(A)
            retained += _csr_bytes(A)
        del metric, sbp, field, magnitude, magnetic, matrices, rows, A
    finish_matrix(writer, "wall/K", cuts, stiffness_received, max_stiffness_nnz)
    retained -= sum(cols.nbytes for cols in stiffness_received.values())
    del stiffness_received
    writer.metadata.update(wall_solve_sizes=block_sizes,
        face_counts=[len(q["face_ids"]) for q in parallel],hit_counts=[len(q["wall_ids"]) for q in parallel])
    patterns = {}
    for name,key in (("parallel/nodal/C","C"),("parallel/nodal/stiffness","K_N"),("parallel/wall_hits/trace","Rwall"),
                     ("parallel/faces/L","L"),("parallel/faces/R","R")):
        matrices = [q[key] for q in parallel]
        budget.require(_sparse_route_workspace(matrices, cuts), "Sparse export routes", retained=retained)
        write_matrix(writer,name,matrices,cuts,stencils=key in ("L","R"),
                     patterns=patterns if key in ("C","K_N") else None)
    from ._nodal_transpose import write_nodal_transposes
    write_nodal_transposes(writer, parallel, cuts, patterns, budget, retained)
    for key,matrices in wall_matrices.items():
        budget.require(_sparse_route_workspace(matrices, cuts), "Wall export routes", retained=retained)
        write_matrix(writer,"wall/"+key,matrices,cuts)
    del wall_matrices, matrices
    _write_dirichlet(writer,parallel,cuts,layout.P,patterns,budget,retained)
    del patterns
    _limiter(writer,[q["K_N"] for q in parallel],cuts,budget)
