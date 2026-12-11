"""Rebuild the discrete conormal trace and its node support for manufactured tests."""
from dataclasses import replace

import jax
import numpy as np
from scipy import sparse

from ..operators.nodal.sbp_laplacian_assembly import LaplacianAssembly
from ..operators.nodal.sbp_laplacian_plan import LaplacianMetric
from ..operators.parallel.case_sparse import transpose_rows
from ..operators.parallel.owner_routes import csr_piece, owner_array
from ..operators.parallel.owner_sparse import HaloCSR
from ..operators.perp import sbp_owner as sbp


def wall_flux(mesh,layout,slabs,nodes,boundary,metrics):
    width = sbp.PLAN_HALO
    P,E = layout.P,layout.n_eta
    routes = {}
    for p in range(slabs.parts):
        planes = slabs.plane_ids(p,width)
        ids = np.unique((planes[:,None]*P+np.arange(P,dtype=np.int32)).ravel())
        for peer in set(np.searchsorted(np.asarray(slabs.edges[1:])*P,ids,side="right"))-{p}:
            a,b = np.asarray(slabs.edges[peer:peer+2])*P
            routes[p,int(peer)] = ids[(ids>=a)&(ids<b)].astype(np.int32)
    delta = tuple(sorted({(p-q)%mesh.size for p,q in routes}))
    stride = max(map(len,routes.values()),default=0)
    matrices = {}
    for p,data in metrics.items():
        planes = slabs.plane_ids(p,width)
        which = np.arange(len(planes))
        if len(planes)>=E:
            planes,which = np.unique(planes,return_index=True)
        center = np.where(np.isin(planes,slabs.plane_ids(p)))[0]
        g = data.laplacian
        lap = sbp._laplacian_window(replace(layout,n_eta=len(planes)),
            LaplacianMetric(g.A_log[which],g.J_log[which],g.ginv_u[which]),
            data.aee_h[which],data.tau,data.tau_w)
        shared = dict(A=lap.A,auu=lap.auu_f,att=lap.att_h,aee=lap.aee_h,
                      c_core=1.,c_wall=1.,s_in=1.,s_wall=1.,Ge_diag=None)
        assembly = LaplacianAssembly(lap,shared=shared)
        N = assembly.st.N
        A = assembly.flux_ops()[2][(center[:,None]*N+np.arange(N)).ravel()].tocsr()
        indices = planes[A.indices//P]*P + A.indices%P
        F = sparse.csr_matrix((A.data,indices,A.indptr),shape=(A.shape[0],nodes.n))
        F.sum_duplicates()
        F.sort_indices()
        matrices[p] = F
    nnz = owner_array(mesh,{p:np.asarray([F.nnz],np.int32) for p,F in matrices.items()})
    capacity = max(1,int(jax.numpy.max(nnz).addressable_data(0)))
    empty = np.empty(0,np.int32)
    pieces = {}
    for p,F in matrices.items():
        requests = []
        slots = []
        send = np.zeros((len(delta),stride),np.int32)
        valid = np.zeros_like(send,dtype=bool)
        for k,d in enumerate(delta):
            recv = routes.get((p,(p-d)%mesh.size),empty)
            outgoing = routes.get(((p+d)%mesh.size,p),empty)
            send[k,:len(outgoing)] = outgoing-slabs.edges[p]*P
            valid[k,:len(outgoing)] = True
            requests.extend(recv)
            slots.extend(nodes.cap+k*stride+np.arange(len(recv)))
        packed = list(csr_piece(p,F,nodes,boundary,{p:np.array(requests,np.int32)},
            {p:np.array(slots,np.int32)}, {p:send},{p:valid},delta,stride,capacity))
        A = sparse.csr_matrix((packed[0],packed[1],packed[2]),shape=(boundary.cap,nodes.cap+len(delta)*stride))
        packed[3:6] = transpose_rows(A,capacity)
        pieces[p] = packed
    arrays = tuple(owner_array(mesh,{p:v[i] for p,v in pieces.items()},packed=True) for i in range(10))
    return HaloCSR(arrays,mesh,boundary.cap,nodes.cap,delta,stride)
