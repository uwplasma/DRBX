"""Construct parallel operators from the addressable owner groups of a built case."""

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .case_sparse import (
    MatrixAction, expand_face_stencils, load_matrix, padded, path, read_csr,
    read_ids, read_stencils, stiffness_difference,
)
from .face_stencils import pack_face_stencils, pack_wall_stencils
from .owner_routes import owner_array
from .owner_runtime import OwnedRuntime, face_weights
from .owner_sparse import OwnedSolve
from .wall_correction import pack_wall_correction


class LocalLayout:
    """Accept already owner-ordered rows, with or without neutral padding."""
    def __init__(self,n,cap,parts,ids):
        self.n,self.cap,self.parts,self.ids_by_owner=n,cap,parts,ids

    @classmethod
    def contiguous(cls, cuts, owners=None):
        counts = np.diff(cuts)
        cap = int(max(counts))
        rows = {i:padded(np.arange(a,b,dtype=np.int32),cap,-1)
                for i,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])) if owners is None or i in owners}
        return cls(int(cuts[-1]),cap,len(counts),rows)

    @classmethod
    def from_rows(cls, rows, counts=None):
        counts = list(map(len,rows.values())) if counts is None else counts
        cap = max(1,max(counts))
        return cls(sum(counts),cap,len(counts),{i:padded(v,cap,-1) for i,v in rows.items()})

    def put(self,x,mesh,neutral=0):
        if not isinstance(x,dict):
            raise ValueError('Pass a sharded JAX array or a mapping from owner to local rows')
        arrays=[]
        for owner,device in enumerate(mesh.devices.flat):
            if device.process_index!=jax.process_index():
                continue
            v=np.asarray(x[owner])
            tail=v.shape[1:]
            if len(v)!=self.cap:
                count=int(np.sum(self.ids_by_owner[owner]>=0))
                if len(v)!=count:
                    raise ValueError('Owner input row count differs from the product')
                padded=np.empty((self.cap,)+tail,v.dtype);padded[...] = neutral;padded[:count]=v;v=padded
            arrays.append(jax.device_put(v,device))
        return jax.make_array_from_single_device_arrays((self.parts*self.cap,)+tail,
                   NamedSharding(mesh,P('records')),arrays)


def _solve(reader,mesh,nodes):
    sizes = reader.metadata["wall_solve_sizes"]
    width = max(1,max((n for owner in sizes for n in owner),default=0))
    count = max(1,max(map(len,sizes)))
    pieces = {}
    for owner in nodes.ids_by_owner:
        ids = np.zeros((count,width),np.int32)
        valid = np.zeros_like(ids,dtype=bool)
        piv = np.broadcast_to(np.arange(width,dtype=np.int32),(count,width)).copy()
        lu = np.broadcast_to(np.eye(width),(count,width,width)).copy()
        support = np.zeros(nodes.cap,bool)
        for i,n in enumerate(sizes[owner]):
            prefix = path(owner,f"parallel/mass_solve/{i}/")
            indices = reader.read(prefix+"rows")
            ids[i,:n] = indices
            valid[i,:n] = True
            support[indices] = True
            lu[i,:n,:n] = reader.read(prefix+"lu")
            piv[i,:n] = reader.read(prefix+"pivots")
        pieces[owner] = (ids,lu,piv,valid,support)
    arrays = tuple(owner_array(mesh,{p:v[k] for p,v in pieces.items()},packed=k!=4) for k in range(5))
    return OwnedSolve(arrays,mesh,nodes.cap), pieces


def load_owner_parallel(reader, options, *, devices=None, need_ion=False):
    md = reader.metadata
    for name,key in (("owner_count","owners"),("resolution","resolution"),("symmetry","symmetry"),
                     ("field_periods","nfp"),("tau","tau"),("mu","mu")):
        if getattr(options,name) not in (None,md[key]):
            raise ValueError(f"Case {key} differs from runtime options")
    devices = jax.devices("cpu") if devices is None else devices
    options.check_cpu_device_capacity(len(devices))
    selected = tuple(devices[:md["owners"]])
    if len(set(selected))!=len(selected) or {d.platform for d in selected} not in ({"cpu"},{"gpu"}):
        raise ValueError("One distinct CPU or GPU device per owner is required")
    mesh = Mesh(np.asarray(selected),("records",))
    owners = [p for p,d in enumerate(selected) if d.process_index==jax.process_index()]
    rt = OwnedRuntime()
    rt.mesh = mesh
    rt.nodes = LocalLayout.contiguous(np.asarray(md["owner_plane_offsets"])*md["nodes_per_plane"],owners)
    def rows(name):
        return {p:reader.read(path(p,name)) for p in owners}
    def ids(name):
        return {p:read_ids(reader,path(p,name)) for p in owners}
    rt.walls = LocalLayout.from_rows(ids("layout/hit_ids"),md["hit_counts"])
    rt.records = LocalLayout.from_rows(ids("layout/face_ordinals"),md["face_counts"])
    n,w,f = rt.nodes,rt.walls,rt.records
    h = n.put(rows("mass/parallel"),mesh,1)
    legs = rows("parallel/wall_hits/leg")
    flux = rows("parallel/wall_hits/flux")
    leg = w.put(legs,mesh)
    rt.p = dict(H=h,leg=leg,sg=jax.numpy.sign(leg),mu=w.put(flux,mesh))
    rt.params = (md["tau"],md["mu"])
    for name,value in zip(("tau","mu_model"),rt.params):
        rt.p[name] = jax.make_array_from_process_local_data(NamedSharding(mesh,P()),np.asarray(value))
    rt.p["blocks"], blocks = _solve(reader,mesh,n)
    coupling = trace = None
    single_gpu = len(selected) == 1 and owners and selected[0].platform == "gpu"
    if single_gpu:
        coupling = {0: read_csr(reader, "parallel/nodal/C", 0, n.n)}
        trace = {0: read_csr(reader, "parallel/wall_hits/trace", 0, n.n)}
        correction = pack_wall_correction(blocks[0], trace[0], flux[0] * np.sign(legs[0]),
                                          coupling[0], selected[0], need_ion=need_ion)
        if correction is not None:
            rt.p["wall_correction"] = correction
            packed = pack_wall_stencils(trace[0], selected[0])
            if packed is not None:
                rt.p["wall_stencils"] = packed
    del blocks
    c = load_matrix(reader,mesh,"parallel/nodal/C",n,n,matrices=coupling)
    del coupling
    ct = load_matrix(reader,mesh,"parallel/nodal/CT",n,n)
    rt.p.update(C=c,CT=ct,G=MatrixAction(c,left=1/h),
                D=MatrixAction(ct,left=-1/h))
    rt.p["R"],rt.p["RT"] = load_matrix(reader,mesh,"parallel/wall_hits/trace",n,w,local_transpose=True,matrices=trace)
    del trace
    stiffness = {p:read_csr(reader,"parallel/nodal/stiffness",p,n.n) for p in owners}
    rt.KN = load_matrix(reader,mesh,"parallel/nodal/stiffness",n,n,matrices=stiffness)
    rt.B = MatrixAction(rt.KN,left=1/h)
    rt.BT = load_matrix(reader,mesh,"parallel/nodal/BT",n,n)
    rt.LN = MatrixAction(rt.KN,left=-1/h)
    name = "parallel/nodal/dirichlet_stiffness"
    dirichlet = {i: read_csr(reader, name, i, n.n) for i in owners}
    rt.KD = load_matrix(reader, mesh, name, n, n, matrices=dirichlet)
    rt.p["dirichlet_row_abs_sum"] = n.put(
        {i: np.asarray(abs(a).sum(axis=1)).ravel() for i, a in dirichlet.items()}, mesh)
    if single_gpu:
        rt.p["velocity_delta"] = stiffness_difference(dirichlet[0], stiffness[0], selected[0])
    del dirichlet
    rt.wall_ids = w.put(w.ids_by_owner,mesh,-1)
    stencils = {p:read_stencils(reader,p) for p in owners}
    for name in ("L","R"):
        key = "parallel/faces/"+name
        if single_gpu:
            owner = owners[0]
            prefix = path(owner, key)
            codes = reader.read(prefix + "/stencil")
            data = reader.read(prefix + "/data")
            packed = pack_face_stencils(stencils[owner], codes, data, f.cap, n.cap, selected[0])
            if packed is not None:
                setattr(rt, name, packed)
                continue
            obs = {owner: expand_face_stencils(stencils[owner], codes, data, n.n)}
        else:
            obs = {p:read_csr(reader,key,p,n.n,stencils=stencils[p]) for p in owners}
        setattr(rt,name,load_matrix(reader,mesh,key,n,f,matrices=obs,transpose=True))
    rt.meta = face_weights(f.put(rows("parallel/faces/ell"), mesh, 1),
                           f.put(rows("parallel/faces/mu"), mesh, 0))
    rt.meta["ids"] = f.put(ids("parallel/faces/ids"),mesh,-1)
    rt.meta["valid"] = f.put({p:v>=0 for p,v in f.ids_by_owner.items()},mesh)
    rt.structure = dict(owned_node_counts=np.diff(md["owner_plane_offsets"])*md["nodes_per_plane"],
                        owned_wall_counts=md["hit_counts"],owned_record_counts=md["face_counts"],record_cap=f.cap)
    rt.rhs_chunk = 65536 if selected[0].platform == "gpu" and f.cap >= 65536 else 16384
    rt.cache_chunk = 4096
    rt.configure()
    return rt,stiffness
