"""Write compact operator groups from the completed parallel and perpendicular geometry."""
from ._limiter_layout import write_limiter as _limiter

import numpy as np
from scipy import sparse

from ..operators.parallel.case_sparse import (
    finish_matrix, path, write_ids, write_matrix, write_stencils,
)


# Locked coefficients used by the coupled loader and gathered wall producer.
CHI = np.array([.01, 400., 11., 5.6, 180., .06])
D = np.array([1., 1.2, 1.4, 0., 0., .8]) * 1e-5


def _wall_rows(p, owner, layout, magnetic, metric):
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec

    from ..build_mesh import current_mesh
    from ..operators.nodal.sbp_operators import TWO_PI, radial_block

    E, P = layout.n_eta, layout.P
    a, b = p.edges[owner:owner + 2]
    ring = layout.blocks[-1]
    N = ring.N
    wall = layout.walls[0]
    if wall.block_idx != len(layout.blocks) - 1 or wall.side != "outer":
        raise ValueError("Nodal wall export requires an outer ring wall")
    tw = radial_block(ring.m, "sbp_cubic_trace").tR
    tc = ring.radial.tR
    radial = np.flatnonzero((tw != 0.) | (tc != 0.))
    nodes = layout.offsets[-1] + (radial[None, :] * N + np.arange(N)[:, None])
    source = np.arange(b-a)[:, None, None] * P + nodes
    ref = p.read(owner, leaves=("wall_J", "wall_ginv_u"))
    nsites = (b-a)*N
    mesh = current_mesh()
    spec = PartitionSpec(mesh.axis_names[0]) if mesh is not None else None
    sharding = jax.sharding.NamedSharding(mesh, spec) if mesh is not None else None
    weight = np.asarray(layout.wxy)[nodes]
    wm = np.array([2., 1.5, 1.5])
    A = np.array([[4, 2, 2], [8/3, 14/3, 4/3], [8/3, 4/3, -2.]])
    ev, V = np.linalg.eigh(np.sqrt(wm)[:, None] * A / np.sqrt(wm)[None, :])
    V /= np.sqrt(wm)[:, None]
    nradial = len(radial)

    def gather(values):
        return values.reshape((-1, *values.shape[2:]))[source].reshape((nsites, nradial, *values.shape[2:]))

    def place(values):
        if mesh is None:
            return jnp.asarray(values)
        pad = -nsites % mesh.size
        if pad:
            values = jnp.concatenate((values, jnp.broadcast_to(values[-1], (pad, *values.shape[1:]))))
        return jax.device_put(values, sharding)

    def evaluate(h, jac, B, Ku, bu, wall_j, g_uu, w):
        root = jnp.sqrt(g_uu)
        cf = (jac * Ku / B) @ tc[radial] * wall.sign
        eigenvalues = jnp.maximum(cf[:, None] * ev, 0.)
        return dict(Js=wall_j * root, curvature_flux=cf,
                    hw=jnp.einsum("r,srd->sd", tw[radial], h),
                    bn=(bu @ tw[radial]) / root,
                    trace_gram=jnp.full_like(cf, np.sum(tw[radial]**2)),
                    mass_trace_gram=(1/(jac * w * layout.deta)) @ (tw[radial]**2),
                    A0plus=jnp.einsum("ij,hj,kj,k->hik", V, eigenvalues, V, wm)
                    * jnp.array([True, False, True])[None, :, None])

    # Both trace stencils are supported entirely by the polar ring. Its block
    # frame is the logical frame; the core frame and its shell solve are unused.
    inputs = (gather(metric["h"]), gather(metric["jac"]), gather(metric["B"]), gather(metric["K"][..., 0]),
              magnetic["b"][:, 0][source].reshape(nsites, nradial),
              ref["wall_J"].ravel(), ref["wall_ginv_u"][..., 0].ravel(),
              np.broadcast_to(weight, (b-a, *weight.shape)).reshape(nsites, nradial))
    fn = evaluate if mesh is None else jax.shard_map(evaluate, mesh=mesh,
            in_specs=spec, out_specs=spec, check_vma=False)
    rows = {key: value[:nsites] for key, value in jax.jit(fn)(*(place(x) for x in inputs)).items()}
    if not all(bool(jnp.isfinite(value).all()) for value in rows.values()):
        raise ValueError("Nonfinite wall operator input or measure")

    def trace(weights):
        # Match the SBP plane ordering with columns in global node coordinates.
        matrix = sparse.csr_matrix((np.tile(weights[radial], nsites), (source + a*P).ravel(),
                                    np.arange(nsites + 1)*nradial), shape=(nsites, E*P))
        matrix.eliminate_zeros()
        return matrix

    return rows, dict(T=trace(tw), Tc=trace(tc)), TWO_PI / N * layout.deta


def _csr_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _sparse_route_workspace(matrices, cuts):
    if len(matrices) == 1:
        return 0
    # The receiver mask is one boolean per canonical node. The accumulated
    # requests hold each peer's canonical column at most once per receiver.
    return cuts[-1] * (1 + 12 * len(matrices))


def _write_dirichlet(writer, parallel, cuts, width, patterns, budget, retained):
    from ._wall_stiffness import add_dirichlet_grams
    from ..operators.parallel.case_sparse import write_matrix_owner

    name = "parallel/nodal/dirichlet_stiffness"
    received = {}
    capacity = 0
    for owner, q in enumerate(parallel):
        matrix = add_dirichlet_grams(q["K_N"], q["dirichlet_grams"], int(cuts[owner]), width, budget, retained)
        write_matrix_owner(writer, name, owner, matrix, cuts, received, patterns=patterns)
        capacity = max(capacity, matrix.nnz)
        retained += sum(v.nbytes for (receiver, _), v in received.items() if receiver == owner)
    finish_matrix(writer, name, cuts, received, capacity)


def write_operators(writer, *, options, layout, edges, parallel, perp, evaluator, memory_budget_bytes=None):
    from .budget import BuildBudget, available_budget

    budget = BuildBudget(available_budget() if memory_budget_bytes is None else memory_budget_bytes)
    retained = 0
    cuts = np.asarray(edges)*layout.P
    wall_matrices = {name:[] for name in ("T","Tc")}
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
        for key, value in perp.read(owner, leaves=("aee_h", "ge_diag")).items():
            write("perpendicular/setup/" + key, value)
        setup = dict(tau=float(perp.tau), tau_w=float(perp.tau_w), rings_per_block=int(perp.rings_per_block))
        if owner and setup != writer.metadata["perpendicular_setup"]:
            raise ValueError("Global perpendicular penalties differ across owners")
        writer.metadata["perpendicular_setup"] = setup
        for key,ids in (("layout/face_ordinals",q["record_ids"]),("layout/hit_ids",q["wall_ids"]),
                        ("parallel/faces/ids",q["face_ids"])):
            write_ids(writer,path(owner,key),ids)
        for key,raw in (("mass/parallel",q["H"]),("parallel/faces/ell",q["ell"]),("parallel/faces/mu",q["mu"])):
            if hasattr(raw, "chunks"):
                writer.write_chunks(path(owner,key), raw.shape, raw.dtype, raw.chunks)
            else:
                write(key,raw)
        write("parallel/wall_hits/points", q["endpoint_hits"])
        write("parallel/wall_hits/launch_nodes", q["launch_nodes"])
        for name, blocks in q["wall_fields"].items():
            writer.write_chunks(path(owner, "parallel/wall_hits/"+name),
                                (len(q["wall_ids"]),), np.float64, blocks)
        sizes = []
        for i,(ids,lu,piv) in enumerate(q["blocks"]):
            sizes.append(len(ids))
            for k,x in (("rows",ids),("lu",lu),("pivots",piv)):
                write(f"parallel/mass_solve/{i}/{k}",x)
        block_sizes.append(sizes)
        if not hasattr(q["K_N"], "device_windows"):
            for key in ("L","R","K_N"):
                q[key].sum_duplicates()
                q[key].sort_indices()
            q["K_N"].eliminate_zeros()
        write_stencils(writer, owner, {k:q[k] for k in ("L","R")}, budget=budget, retained=retained)
        budget.require(320 * planes * layout.P, "Nodal magnetic sampling", retained=retained)
        from ..build_mesh import current_mesh
        points = metric["points"].reshape(-1,3)
        if current_mesh() is None:
            field, magnitude, _, _ = evaluator(points)
            magnetic = {"b": field / magnitude[:,None]}
        else:
            magnetic = {"b": evaluator.direction(points, current_mesh())}
        rows, matrices, Om = _wall_rows(perp, owner, layout, magnetic, metric)
        for key,value in rows.items():
            write("wall/"+key,value)
        writer.metadata["boundary_measure"] = Om
        for key,A in matrices.items():
            wall_matrices[key].append(A)
            retained += _csr_bytes(A)
        del metric, magnetic, points, matrices, rows, A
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
    from ..operator_build.parallel.endpoint import write_endpoint
    write_endpoint(writer, layout, edges, parallel, perp, evaluator, budget)
