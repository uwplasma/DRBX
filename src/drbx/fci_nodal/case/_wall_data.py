"""Write compact operator groups from the completed parallel and perpendicular geometry."""
from ._limiter_layout import write_limiter as _limiter

import numpy as np
from scipy import sparse

from ..operators.parallel.case_sparse import (
    finish_matrix, path, write_ids, write_matrix, write_matrix_owner, write_matrix_windows, write_stencils,
)


# Locked coefficients used by the coupled loader and gathered wall producer.
CHI = np.array([.01, 400., 11., 5.6, 180., .06])
D = np.array([1., 1.2, 1.4, 0., 0., .8]) * 1e-5


def _wall_map_window(layout, a, b, extended, aee_face, tau, tau_w, workspace):
    import jax
    import jax.numpy as jnp
    from ..build_mesh import current_mesh
    from ._wall_stiffness import assemble_energy
    from ._wall_energy import energy_structure, energy_weights
    from ..operators.perp import sbp_owner as owner_sbp

    mesh = current_mesh()
    if mesh is None:
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ('work',))
    E, P = layout.n_eta, layout.P
    width = owner_sbp.F_HALO
    metric_width = owner_sbp.PLAN_HALO
    planes = np.arange(a-width, b+width) % E
    aee = jnp.pad(aee_face, ((width - metric_width, width - metric_width), (0, 0)))
    if len(planes) >= E:
        # Use canonical order on a fully covered ring, including its sparse
        # accumulation order. Only the owned rows are retained.
        planes, indices = np.unique(planes, return_index=True)
        extended = {key: v[indices] for key, v in extended.items()}
        wanted = np.arange(a-metric_width,b+metric_width) % E
        aee = jnp.zeros((E,P), dtype=jnp.float64).at[wanted].set(aee_face)
        owned = np.arange(a,b)
    else:
        owned = np.arange(width, width+b-a)
    structure, trace, measure, interp, wf = energy_structure(layout, len(planes))
    weights = energy_weights(layout, jnp.asarray(extended['A']), aee, tau, measure, interp, wf, mesh)
    N = layout.blocks[-1].N
    nodes = (owned[:,None]*P+np.arange(P)).ravel()
    walls = (owned[:,None]*N+np.arange(N)).ravel()
    T = trace[walls][:, nodes].tocsr()
    K = assemble_energy(structure, weights, nodes, planes, P, E, workspace=workspace)
    return T, K, measure


def _wall_maps(p, owner, layout, budget, retained):
    from ..operators.perp.sbp_laplacian_apply import F_HALO, PLAN_HALO

    begin, end = p.edges[owner:owner + 2]
    from ..operator_build.parallel.row_csr import RowCSR
    trace, windows = [], []
    offset = 0
    held = retained
    a = begin
    while a < end:
        room = min(budget.limit - held, budget.remaining("Wall stiffness windows"))
        count = min(8, end - a)
        while count > 1 and _wall_workspace(layout, count) > room:
            count -= 1
        budget.require(_wall_workspace(layout, count), "Wall stiffness window", retained=held)
        extended = {"A": p.read_window("A", a - F_HALO, a + count + F_HALO)}
        faces = p.read_window("aee_h", a - PLAN_HALO, a + count + PLAN_HALO)
        T, K, measure = _wall_map_window(layout, a, a + count, extended, faces, p.tau, p.tau_w, room)
        trace.append(T)
        windows.extend((offset + lo, offset + hi, ptr, col, data)
                       for lo, hi, ptr, col, data in K.device_windows())
        offset += K.shape[0]
        held += _csr_bytes(T) + K.nbytes
        a += count
    if len(trace) > 1:
        budget.require(3 * sum(_csr_bytes(T) for T in trace), "Wall trace blocks", retained=held)
        T = sparse.block_diag(trace, format="csr")
    return T, RowCSR((offset, layout.n_eta*layout.P), windows), measure


def _wall_rows(p, owner, layout, magnetic, metric, budget, retained):
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec

    from ..build_mesh import current_mesh
    from ..operators.nodal.sbp_operators import radial_block

    T, stiffness, measure = _wall_maps(p, owner, layout, budget, retained)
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

    def canonical(matrix):
        return sparse.csr_matrix((matrix.data, matrix.indices + a*P, matrix.indptr),
                                 shape=(matrix.shape[0], E*P))

    broad = sparse.csr_matrix((np.tile(tc[radial], N), nodes.ravel(),
                               np.arange(N+1)*nradial), shape=(N, P))
    broad.eliminate_zeros()
    matrices = dict(T=canonical(T), Tc=canonical(sparse.block_diag([broad]*(b-a), format="csr")))
    return rows, matrices, stiffness, measure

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
        rows, matrices, stiffness, Om = _wall_rows(perp,owner,layout,magnetic,metric,budget,retained)
        if hasattr(stiffness, "device_windows"):
            budget.require(12 * cuts[-1], "Wall stiffness export", retained=retained + stiffness.nbytes)
            write_matrix_owner(writer, "wall/K", owner, stiffness, cuts, stiffness_received)
            nnz = stiffness.nnz
        else:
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
        del metric, magnetic, points, matrices, rows, A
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
    from ..operator_build.parallel.endpoint import write_endpoint
    write_endpoint(writer, layout, edges, parallel, perp, evaluator, budget)
