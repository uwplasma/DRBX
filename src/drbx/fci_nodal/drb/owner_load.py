"""Load perpendicular, parallel, wall and limiter operators onto their common owner mesh."""
from dataclasses import dataclass, replace

import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from ..operators.perp import sbp_owner as sbp
from ..operators.perp.sbp_laplacian_apply import ring_derivative_matrices
from ..operators.perp.rhs_options import (
    FIELD_NAMES, PerpendicularOptions, NodalPerpendicularParams,
)
from ..operators.parallel.owner_products import LocalLayout, load_owner_parallel
from ..options import FLOATING_WALL
from .operator import Plan
from .owner_route_store import addressable, replicate
from .rank_runtime import sbp_slices



@dataclass(frozen=True)
class OwnerResolution:
    plan: Plan
    q: object
    slabs: sbp.SlabLayout
    p_walls: LocalLayout
    wall_grid: object
    node_active: object
    hit_active: object


def perpendicular_partition_specs(plan):
    shard = P(sbp.AXIS)
    def specs(tree, fields):
        shape = jax.tree.map(lambda _: P(), tree)
        return replace(shape, **{name:shard for name in fields if getattr(tree, name) is not None})
    return sbp.OwnerPlan(specs(plan.nodal, sbp.NODAL_PLANE_FIELDS),
                         specs(plan.laplacian, sbp.PLANE_FIELDS),
                         *(jax.tree.map(lambda _: shard, f) for f in plan[2:]))


def _put_plans(plans, mesh):
    devices = [d for _,d in addressable(mesh)]
    # Short scalar rings can keep the entire PCG loop in a GPU command buffer.
    lap = plans[0].laplacian
    if mesh.size == 1 and devices[0].platform == "gpu" and lap.structure.N <= 128:
        lap = replace(lap, ring_derivatives=ring_derivative_matrices(lap.structure.N))
        plans = [plans[0]._replace(laplacian=lap)]
    sharded = NamedSharding(mesh, P(sbp.AXIS))
    replicated = NamedSharding(mesh, P())
    def place(spec, x, *others):
        if spec:
            pieces = [jax.device_put(np.asarray(value)[None], device)
                      for value, device in zip((x, *others), devices, strict=True)]
            return jax.make_array_from_single_device_arrays((mesh.size, *x.shape), sharded, pieces)
        if any(not np.array_equal(x, other) for other in others):
            raise ValueError('P in-plane templates or global penalties differ across owners')
        return jax.device_put(x, replicated) if len(devices)==mesh.size else replicate(mesh,x)
    return jax.tree.map(place, perpendicular_partition_specs(plans[0]), *plans)


def _plane_layout(slabs, width, *, owners=None):
    cap = slabs.capacity * width
    ids = {}
    for owner, (a, b) in enumerate(zip(slabs.edges[:-1], slabs.edges[1:])):
        if owners is not None and owner not in owners:
            continue
        ids[owner] = np.pad(np.arange(a*width, b*width, dtype=np.int32),
                            (0, cap-(b-a)*width), constant_values=-1)
    return LocalLayout(slabs.n_eta*width, cap, slabs.parts, ids)


def _load_limiter(reader, q, stiffness, *, group="limiter", matrix=None, local_edges=None):
    from ..operators.parallel.case_sparse import padded, path
    from ..operators.parallel.owner_routes import Requests, owner_array
    from .afc import OwnerLimiterGraph
    from .limiter_extrema import interval_indices

    mesh,nodes = q.mesh,q.nodes
    matrix = q.KN if matrix is None else matrix
    meta = reader.metadata[group]
    edges,ends = meta["edge_capacity"],meta["end_capacity"]
    pieces = {}
    levels, tables = 0, None
    for p,owned in nodes.ids_by_owner.items():
        A = stiffness[p]
        def read(key):
            return reader.read(path(p,group+"/"+key))
        pos,right = read("entries"),read("right")
        left = np.searchsorted(A.indptr[1:], pos, side="right").astype(np.int32)
        item = dict(i=padded(left,edges,nodes.cap),
                    j=padded(right,ends,nodes.cap),weights=padded(A.data[pos],edges),diag=read("diagonal"),
                    edge_valid=np.arange(edges)<len(pos))
        if mesh.size == 1 and mesh.devices.flat[0].platform == "gpu" and A.nnz == matrix.arrays[1].shape[1]:
            # Single-owner node columns are canonical and have no halo or padding.
            if (local_edges is not None and len(pos) == edges == ends == len(right)
                    and np.array_equal(A.indices[pos], right)):
                local_edges.append((left, right, item["weights"]))
            item["row"], indices, levels = interval_indices(A.indptr, A.indices, nodes.cap)
            tables = jax.device_put(indices, mesh.devices.flat[0])
        else:
            row = np.repeat(np.arange(A.shape[0],dtype=np.int32),np.diff(A.indptr))
            item["row"] = padded(row,matrix.arrays[0].shape[1],nodes.cap)
        for name,cap in (("forward",edges),("reverse",ends)):
            desc = meta[name]
            delta,width = desc["delta"],desc["width"]
            if delta:
                ix = read(name+"/slots")
            elif name == "forward":
                ix = A.indices[pos]-owned[0]
            else:
                ix = np.arange(len(right),dtype=np.int32)
            send = np.zeros((len(delta),width),np.int32)
            for k,d in enumerate(delta):
                v = read(f"{name}/send_{d}")
                send[k,:len(v)] = v
            item[name+"_slots"],item[name+"_send"] = padded(ix,cap),send
        pieces[p] = item
    def pack(key):
        return owner_array(mesh,{p:x[key] for p,x in pieces.items()},packed=True)
    def request(name):
        return Requests(pack(name+"_slots"),pack(name+"_send"),tuple(meta[name]["delta"]),meta[name]["width"])
    return OwnerLimiterGraph(matrix,pack("row"),pack("i"),pack("j"),pack("weights"),
        nodes.put({p:x["diag"] for p,x in pieces.items()},mesh),
        nodes.put({p:a>=0 for p,a in nodes.ids_by_owner.items()},mesh),pack("edge_valid"),
        request("forward"),request("reverse"),tables,levels)


def case_layout(md):
    """The canonical nodal layout of a case."""
    from ..operator_build.perp.sbp_setup import _layout

    identity = dict(n=md["resolution"],n_eta=md["eta_planes"])
    if "shape" in md:
        identity["shape"] = md["shape"]
    layout = _layout(identity)
    if layout.P!=md["nodes_per_plane"]:
        raise ValueError("Case node count differs from the canonical layout")
    return layout


def load_case_resolution(reader, options, *, devices=None, mms=False, ampere_preconditioner=None, wall_law=None):
    """Place canonical data and rebuild templates using only addressable owner groups."""
    from ..operators.parallel.case_sparse import load_matrix, path, read_csr
    from .wall_plan import OwnerWallGrid
    from .walls import WallOps

    md = reader.metadata
    layout = case_layout(md)
    slabs = sbp.SlabLayout(layout.n_eta,options.owner_count)
    if tuple(md["owner_plane_offsets"])!=slabs.edges:
        raise ValueError("Case owner boundaries differ from the canonical partition")
    q,stiffness = load_owner_parallel(reader, options, devices=devices, need_ion=wall_law == FLOATING_WALL)
    mesh,nodes,hits = q.mesh,q.nodes,q.walls
    owners = list(nodes.ids_by_owner)
    def rows(name):
        return {p:reader.read(path(p,name)) for p in owners}
    opts = PerpendicularOptions(fields=FIELD_NAMES,diffusion_kinds=("neumann",)*5+("dirichlet",),
        phi_mode="prescribed",psi="phi_plus_tau_pi",phi_rtol=2e-13,phi_maxit=200)
    metrics = {p:{k:reader.read(path(p,"perpendicular/metric/"+k)) for k in ("h","jac","B","K","A","ginv_u")}
               for p in owners}
    setup = {p:dict(md["perpendicular_setup"],**{k:reader.read(path(p,"perpendicular/setup/"+k))
               for k in ("aee_h","ge_diag")}) for p in owners}
    q.p["B2"] = nodes.put({p:x["B"].ravel()**2 for p,x in metrics.items()},mesh,1)
    data = sbp_slices(mesh,slabs,metrics,setup)
    shift = options.beta_hat * options.mu if ampere_preconditioner == "shifted" else None
    plans = {p: sbp.build_owner_plan(layout, slabs, p, data[p], c_kappa=opts.laplacian_c_kappa,
                                  shift=shift) for p in owners}
    H = nodes.put({p:v.nodal.Hp[:slabs.counts[p]].ravel()*layout.deta for p,v in plans.items()},mesh,1)
    boundary = layout.walls[0]
    width = layout.blocks[boundary.block_idx].sides[boundary.side].N
    pw = _plane_layout(slabs,width,owners=owners)
    wall = dict(H=H,Om=replicate(mesh,md["boundary_measure"]),gi=replicate(mesh,1.),F=None)
    for key in ("Js","curvature_flux","hw","bn","trace_gram","mass_trace_gram","A0plus"):
        wall[key] = pw.put(rows("wall/"+key),mesh,1 if key in ("Js","trace_gram","mass_trace_gram") else 0)
    area_ratio = hits.put(rows("parallel/wall_hits/area_ratio"),mesh,1)
    wall["wall_foot_to_hit_area_ratio"] = area_ratio
    # Vi/Ve rows use the parallel flux-box mass less the wall-side half of each cut leg,
    # ell * (A_hit + A_foot) / 4, so a row volume ends at the leg midpoint where its flux sits.
    volume = abs(q.p["leg"]) * q.p["mu"] * (1 + area_ratio) / 4
    q.p["dirichlet_mass"] = q.p["H"] - (q.p["RT"] @ volume[:,None])[:,0]
    if float(jax.numpy.min(q.p["dirichlet_mass"])) <= 0:
        raise ValueError("A Vi/Ve flux-box mass is not positive")
    for key,adjoint in (("T","TT"),("Tc","TcT")):
        wall[key],wall[adjoint] = load_matrix(
            reader,mesh,"wall/"+key,nodes,pw,local_transpose=True)
    if mms:
        from ..mms.wall_flux import wall_flux
        wall["F"] = wall_flux(mesh,layout,slabs,nodes,pw,data)
    local_edges = []
    graph = _load_limiter(reader, q, stiffness, local_edges=local_edges)
    sites = _plane_layout(slabs,width*16,owners=owners)
    endpoint = {}
    for name, target in (("gradient",nodes),("trace",sites),("heat_lift",sites),("traction",sites)):
        endpoint[name] = load_matrix(reader,mesh,"endpoint/"+name,nodes,target,transpose=True)
    for key in ("weight","traction_weight"):
        endpoint[key] = sites.put(rows("endpoint/"+key),mesh)
    heat_rows = {i:read_csr(reader,"endpoint/heat",i,nodes.n) for i in owners}
    if "velocity_delta" in q.p:
        from ..operators.parallel.case_sparse import stiffness_difference
        q.p["heat_delta"] = stiffness_difference(heat_rows[0], stiffness[0], mesh.devices.flat[0])
    heat = load_matrix(reader,mesh,"endpoint/heat",nodes,nodes,matrices=heat_rows)
    electron = _load_limiter(reader, q, heat_rows, group="electron_limiter", matrix=heat,
                             local_edges=local_edges)
    shared_edges = None
    if len(local_edges) == 2:
        from .afc import pack_shared_edges
        shared_edges = pack_shared_edges(*local_edges, nodes.n, mesh.devices.flat[0])
    par = NodalPerpendicularParams(replicate(mesh,options.rho_star),replicate(mesh,options.tau),
        replicate(mesh,np.asarray(options.D)))
    plan = Plan(_put_plans(list(plans.values()),mesh),par,q.p,
        replicate(mesh,np.asarray(options.chi)),q.p["H"]/H,replicate(mesh,options.nu),replicate(mesh,options.beta_hat),opts,q.params,
        wall_ops=WallOps(**wall),afc=graph,electron_afc=electron,endpoint=endpoint,runtime_options=options,
        shared_edges=shared_edges)
    def active(layout):
        return layout.put({p:v>=0 for p,v in layout.ids_by_owner.items()},mesh)
    return OwnerResolution(plan,q,slabs,pw,OwnerWallGrid(slabs.counts,width,layout.deta),active(nodes),active(hits))
