"""Compact storage reconstructs sparse routes for the owners on this process."""
from types import SimpleNamespace
import jax
from jax.sharding import Mesh, PartitionSpec
import numpy as np
import pytest
from scipy import sparse

from drbx.fci_nodal.case._wall_data import _limiter
from drbx.fci_nodal.case.budget import BuildBudget
from drbx.fci_nodal.case.storage import CaseReader, CaseWriter
from drbx.fci_nodal.drb import afc
from drbx.fci_nodal.drb.owner_load import _load_limiter
from drbx.fci_nodal.operators.parallel.case_sparse import (
    finish_matrix, load_matrix, path, read_csr, read_stencils, write_matrix, write_matrix_windows, write_stencils,
)
from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout
from tests.fci_nodal.support.backend import enable_x64


@pytest.mark.parametrize("parts",[1,2])
def test_cross_owner_sparse_actions(tmp_path,parts):
    devices = jax.devices("cpu")
    if len(devices)<parts:
        pytest.skip("Requires two CPU devices")
    mesh = Mesh(np.asarray(devices[:parts]),("records",))
    K = sparse.csr_matrix([[2.,-1.,1.,-2.],[-1.,3.,-2.,0.],
                           [1.,-2.,3.,-2.],[-2.,0.,-2.,4.]])
    cuts = [0,4] if parts==1 else [0,2,4]
    nodes = LocalLayout.contiguous(cuts)
    rows = {p:K[a:b] for p,(a,b) in enumerate(zip(cuts[:-1],cuts[1:]))}
    filename = tmp_path/"case.nc"
    name = "parallel/nodal/stiffness"
    with CaseWriter(filename) as writer:
        received = {}
        nnz = []
        for p, slab in rows.items():
            windows = [slab[i:i+1] for i in range(slab.shape[0])]
            nnz.append(write_matrix_windows(writer, name, p, windows, cuts, received))
        finish_matrix(writer, name, cuts, received, max(nnz))
        _limiter(writer,list(rows.values()),np.asarray(cuts),BuildBudget(64 << 20))
        for p,A in rows.items():
            write_stencils(writer,p,{"L":A,"R":A})
        for side in ("L","R"):
            write_matrix(writer,"parallel/faces/"+side,list(rows.values()),cuts,stencils=True)
    values = np.array([[3.],[1.],[2.],[5.]])
    u = nodes.put({p:values[ix] for p,ix in nodes.ids_by_owner.items()},mesh)
    with CaseReader(filename) as reader:
        matrix = load_matrix(reader,mesh,name,nodes,nodes,transpose=True)
        graph = _load_limiter(reader,SimpleNamespace(mesh=mesh,nodes=nodes,KN=matrix),rows)
        for p in rows:
            patterns = read_stencils(reader,p)
            for side in ("L","R"):
                prefix = "parallel/faces/"+side
                A = read_csr(reader,prefix,p,nodes.n,stencils=patterns)
                np.testing.assert_array_equal(A.toarray(),rows[p].toarray())
                assert "indices" not in reader.group(path(p,prefix))
        np.testing.assert_allclose(np.asarray(matrix@u),K@values)
        np.testing.assert_allclose(np.asarray(matrix.transpose_apply(u)),K.T@values)
        expected = afc.build_owner_limiter_graph(mesh,nodes,rows,
            {p:(np.array([0]),np.array([0]),np.array([2]),np.array([1.])) if p==0 else
            (np.empty(0,int),np.empty(0,int),np.empty(0,int),np.empty(0)) for p in rows},
            {p:np.array([3.,3.,4.,4.])[ix] for p,ix in nodes.ids_by_owner.items()})
        mass = jax.numpy.ones_like(u[:,0])
        got = afc.owner_action(graph,u[:,0],1.,mass)
        ref = afc.owner_action(expected,u[:,0],1.,mass)
        for a,b in zip(jax.tree.leaves(got),jax.tree.leaves(ref),strict=True):
            np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("rank",[0,1])
def test_rank_sparse_reads_only_its_owner(tmp_path, monkeypatch, rank):
    from drbx.fci_nodal.operators.parallel import case_sparse
    name = "parallel/nodal/C"
    cuts = [0,2,4]
    rows = [sparse.csr_matrix(np.ones((2,4))) for _ in range(2)]
    filename = tmp_path/"case.nc"
    with CaseWriter(filename) as writer:
        write_matrix(writer,name,rows,cuts)
    layout = LocalLayout.contiguous(cuts,owners=[rank])
    mesh = SimpleNamespace(size=2)
    monkeypatch.setattr(case_sparse,"owner_array",lambda mesh,rows,packed: np.stack(list(rows.values())))
    with CaseReader(filename) as reader:
        original = reader.read
        def read(key):
            assert key.startswith(f"owners/{rank:04d}/")
            return original(key)
        monkeypatch.setattr(reader,"read",read)
        matrix = load_matrix(reader,mesh,name,layout,layout,transpose=True)
        assert matrix.delta == (1,)
        assert matrix.width == 2


def test_ids_and_identical_nodal_patterns_share_storage(tmp_path):
    from drbx.fci_nodal.operators.parallel.case_sparse import read_ids, write_ids
    filename = tmp_path/"case.nc"
    contiguous = np.arange(11,23,dtype=np.int64)
    scattered = np.array([0,3,5],np.int64)
    A = sparse.eye(3,format="csr")
    names = ("parallel/nodal/C","parallel/nodal/stiffness")
    with CaseWriter(filename) as writer:
        write_ids(writer,path(0,"layout/face_ordinals"),contiguous)
        write_ids(writer,path(0,"layout/hit_ids"),scattered)
        patterns = {}
        for name,factor in zip(names,(1.,2.)):
            write_matrix(writer,name,[factor*A],[0,3],patterns=patterns)
    with CaseReader(filename) as reader:
        np.testing.assert_array_equal(reader.read(path(0,"layout/face_ordinals")),[11,23])
        np.testing.assert_array_equal(read_ids(reader,path(0,"layout/face_ordinals")),contiguous)
        np.testing.assert_array_equal(read_ids(reader,path(0,"layout/hit_ids")),scattered)
        for key in ("indices","indptr"):
            assert reader.entries[path(0,names[1]+"/"+key)]["alias"] == path(0,names[0]+"/"+key)
        np.testing.assert_array_equal(read_csr(reader,names[1],0,3).toarray(),2*A.toarray())


@pytest.mark.parametrize("pattern", ["shared", "distinct", "different_windows"])
def test_destination_owner_transpose_canonical_across_batches(tmp_path,monkeypatch,pattern):
    from drbx.fci_nodal.case import _nodal_transpose
    # Unequal owners, empty rows, and several incoming entries for a destination
    # in different source batches exercise both destination counts and cursors.
    C = sparse.csr_matrix([[0.,2.,0.,-1.,0.], [0.,0.,0.,0.,0.], [2.,3.,1.,4.,5.],
                           [0.,0.,0.,0.,-2.], [-3.,2.,3.,0.,0.]])
    K = C[:,::-1].tocsr() if pattern == "distinct" else C.copy()
    K.sort_indices()
    K.data = np.arange(1, C.nnz+1, dtype=float)
    mass = np.array([7.,13.,29.,17.,11.])
    cuts = (0,2,5)
    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.operator_build.parallel.row_csr import RowCSR
    filename = tmp_path/"case.nc"
    budget = BuildBudget(1800)
    monkeypatch.setattr(budget, "remaining", lambda stage: budget.limit)
    with build_mesh(min(2, len(jax.local_devices(backend="cpu")))):
        parallel = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            piece = {key: RowCSR.from_blocks(5, [matrix[i:i+1] for i in range(a, b)])
                     for key, matrix in (("C", C), ("K_N", K))}
            if pattern == "different_windows":
                piece["K_N"] = RowCSR.from_blocks(5, [K[a:b]])
            parallel.append(dict(piece, H=mass[a:b]))
        with CaseWriter(filename) as writer:
            _nodal_transpose.write_nodal_transposes(writer,parallel,cuts,{},budget,0)
    with CaseReader(filename) as reader:
        for name, matrix in (("CT", C), ("BT", sparse.diags(1/mass) @ K)):
            expected = matrix.T.tocsr()
            expected.sort_indices()
            for owner,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
                stored = read_csr(reader,"parallel/nodal/"+name,owner,5)
                for field in ("indptr","indices","data"):
                    np.testing.assert_array_equal(getattr(stored,field),getattr(expected[a:b],field))


def test_transpose_partitions_incoming_graph_and_checks_sparse_workspace(monkeypatch):
    from drbx.fci_nodal.case._nodal_transpose import _destinations, write_nodal_transposes
    from drbx.fci_nodal.operator_build.parallel.row_csr import RowCSR
    from drbx.fci_nodal.build_mesh import build_mesh

    # All the edges end on the final two nodes. Splitting at forward nnz counts
    # would leave both high-degree transpose rows in the same receiving window.
    matrix = sparse.coo_matrix((np.ones(12), (np.arange(12), [10,11]*6)), shape=(12,12)).tocsr()
    cuts = (0, 0, 12)
    budget = BuildBudget(64)
    monkeypatch.setattr(budget, "remaining", lambda stage: budget.limit)
    with build_mesh(1):
        empty = RowCSR.from_blocks(12, [])
        data = RowCSR.from_blocks(12, [matrix[:6], matrix[6:]])
        bounds, owners, degree = _destinations([empty, data], cuts, 3)
        assert owners == [1, 1, 1]
        np.testing.assert_array_equal(bounds, [0, 10, 11, 12])
        assert degree == 6
        q = [dict(C=m, K_N=m, H=np.ones(m.shape[0])) for m in (empty, data)]
        with pytest.raises(MemoryError, match="Routing nodal transpose"):
            write_nodal_transposes(None, q, cuts, {}, budget, 0)


@pytest.mark.parametrize("new_wall_coupling",[False,True])
def test_dirichlet_stiffness_and_wall_load_use_perpendicular_mass(tmp_path,new_wall_coupling):
    from drbx.fci_nodal.case._wall_data import _write_dirichlet
    from drbx.fci_nodal.case.budget import BuildBudget

    cuts = np.array([0,2,4])
    n = cuts[-1]
    K = sparse.csr_matrix([[2.,-1.,.5,0.],[-1.,3.,0.,.4],[.5,0.,2.,-.5],[0.,.4,-.5,1.]])
    if new_wall_coupling:
        K[0,1] = K[1,0] = 0.
        K.eliminate_zeros()
    R = sparse.csr_matrix([[.25,.75,0.,0.],[0.,0.,.8,.2],[0.,0.,.5,.5]])
    wall = np.zeros((3,10))
    wall[:,0],wall[:,6],wall[:,8] = [0,2,3],[1.,3.,2.],[.5,.25,1.]
    ratio = np.array([.8,.4,1.2])
    owners = []
    for p,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
        hits = (wall[:,0]//2)==p
        local = R[hits, a:b]
        coef = wall[hits, 6] * ratio[hits] / wall[hits, 8]
        gram = (local.T @ sparse.diags(coef) @ local).toarray()
        owners.append(dict(K_N=K[a:b], dirichlet_grams={p:(np.arange(2), gram)}))
    filename = tmp_path/"case.nc"
    with CaseWriter(filename) as writer:
        patterns = {}
        write_matrix(writer,"parallel/nodal/stiffness",[o["K_N"] for o in owners],cuts,patterns=patterns)
        with enable_x64():
            _write_dirichlet(writer,owners,cuts,2,patterns,BuildBudget(256<<20),0)
    coef = wall[:,6]*ratio/wall[:,8]
    with CaseReader(filename) as reader:
        KD = sparse.vstack([read_csr(reader,"parallel/nodal/dirichlet_stiffness",p,n) for p in range(2)])
        np.testing.assert_allclose(KD.toarray(),(K + R.T@sparse.diags(coef)@R).toarray())
        for p in range(2):
            for field in ("indices","indptr"):
                key = path(p,"parallel/nodal/dirichlet_stiffness/"+field)
                if p==0 and new_wall_coupling:
                    assert "alias" not in reader.entries[key]
                else:
                    assert reader.entries[key]["alias"] == path(p,"parallel/nodal/stiffness/"+field)
        u = np.arange(8,dtype=float).reshape(4,2)/3
        g = np.array([[1.,-.2],[.5,.6],[-.4,1.]])
        mass = np.array([.4,1.,.5,.9])[:,None]
        rhs = (R.T@(coef[:,None]*g)-KD@u)/mass
        np.testing.assert_allclose(rhs,(-K@u + R.T@(coef[:,None]*(g-R@u)))/mass)


@pytest.mark.parametrize("known_supports", [False, True])
def test_stencil_codes_preserve_first_occurrence_across_shards_and_hash_collisions(tmp_path, known_supports):
    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.case.storage import CaseArrays
    from drbx.fci_nodal.operator_build.parallel.row_csr import RowCSR
    from drbx.fci_nodal.operators.parallel.case_sparse import read_ids, write_ids

    # The first two rows deliberately collide under the device grouping hash.
    supports = ((0, 100), (64, 73), (), (5,))
    def matrix(ids):
        groups = [np.asarray(supports[i], np.int32) for i in ids]
        ptr = np.r_[0, np.cumsum([len(row) for row in groups])]
        cols = np.concatenate(groups)
        return sparse.csr_matrix((np.ones(len(cols)), cols, ptr), shape=(len(ids), 101))

    left, right = [0, 1, 0, 2, 1], [2, 3, 0, 3]
    devices = min(2, len(jax.local_devices()))
    with build_mesh(devices) as mesh:
        arrays = CaseArrays({})
        matrices = {side: RowCSR.from_blocks(101, (matrix(ids[:3]), matrix(ids[3:])))
                    for side, ids in (("L", left), ("R", right))}
        if known_supports:
            for side, ids in (("L", left), ("R", right)):
                matrix = matrices[side]
                matrix.stencil_supports = lambda owner: supports[owner]
                matrix.stencil_owner_chunks = tuple(jax.device_put(np.asarray(ids[a:b], np.int32), col.device)
                                                    for a, b, _, col, _ in matrix.device_windows())
        write_stencils(arrays, 0, matrices)
        codes = arrays.arrays[path(0, "parallel/faces/L/stencil")][2]
        assert len(codes) == 2 and all(isinstance(x, jax.Array) for x in codes)
        assert tuple(x.device for x in codes) == tuple(mesh.devices.flat[k % devices] for k in range(2))
        samples = jax.device_put(np.asarray([3, 4, 4, 6], np.int32), jax.sharding.NamedSharding(mesh, PartitionSpec("work")))
        write_ids(arrays, "samples", samples)
        write_ids(arrays, "ordered", range(17, 29))
        filename = tmp_path / "stencils.nc"
        with CaseWriter(filename, arrays.metadata) as writer:
            arrays.export(writer)
    with CaseReader(filename) as reader:
        np.testing.assert_array_equal(reader.read(path(0, "parallel/faces/L/stencil")), left)
        np.testing.assert_array_equal(reader.read(path(0, "parallel/faces/R/stencil")), right)
        ptr, index = read_stencils(reader, 0)
        np.testing.assert_array_equal(ptr, [0, 2, 4, 4, 5])
        np.testing.assert_array_equal(index, [0, 100, 64, 73, 5])
        np.testing.assert_array_equal(read_ids(reader, "samples"), [3, 4, 4, 6])
        np.testing.assert_array_equal(read_ids(reader, "ordered"), np.arange(17, 29))


def test_limiter_diagonal_handles_asymmetric_windows_and_repeated_packets(monkeypatch):
    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.case.storage import CaseArrays
    from drbx.fci_nodal.operator_build.parallel.row_csr import RowCSR

    # The lower triangle deliberately differs. An incoming edge must use the
    # positive weight from the upper triangle, even across device/owner cuts.
    n = 271
    rng = np.random.default_rng(713)
    raw = rng.normal(size=(n, n))
    raw[16] = 0
    raw[89, 90:] = 0
    K = sparse.csr_matrix(raw)
    cuts = np.array([0, 89, n])
    expected_diagonal = K.diagonal().copy()
    left, right = np.where(np.triu(raw, 1) > 0)
    for endpoint in (left, right):
        np.add.at(expected_diagonal, endpoint, raw[left, right])
    budget = BuildBudget(2 << 20)
    # Keep packet sizing deterministic even on a cold JAX process.
    monkeypatch.setattr(budget, "remaining", lambda stage: budget.limit)
    with build_mesh(min(4, len(jax.local_devices(backend="cpu")))):
        matrices = [RowCSR.from_blocks(n, (K[a:min(a + 73, stop)] for a in range(start, stop, 73)))
                    for start, stop in zip(cuts[:-1], cuts[1:])]
        arrays = CaseArrays({})
        _limiter(arrays, matrices, cuts, budget)
        for p, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            def read(key):
                return np.concatenate(arrays.arrays[path(p, "limiter/" + key)][2])
            upper = sparse.triu(K, k=1, format="csr")[a:b]
            want = upper.indices[upper.data > 0]
            local = K[a:b]
            positions = read("entries")
            np.testing.assert_array_equal(local.indices[positions], want)
            np.testing.assert_array_equal(read("right"), right[(right >= a) & (right < b)] - a)
            np.testing.assert_allclose(read("diagonal"), expected_diagonal[a:b], rtol=5e-14, atol=1e-14)


@pytest.mark.parametrize("limit,direction", [(15_000, "forward"), (22_200, "reverse")])
def test_limiter_exchange_routes_respect_memory_budget(monkeypatch, limit, direction):
    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.case.storage import CaseArrays
    from drbx.fci_nodal.operator_build.parallel.row_csr import RowCSR

    # Every left-owner row references the same right-owner nodes. The forward
    # route shares those node keys, while the reverse route has one per edge.
    n = 16
    dense = np.eye(2 * n)
    dense[:n, n:] = 1.
    matrix = sparse.csr_matrix(dense)
    cuts = np.array([0, n, 2 * n])
    budget = BuildBudget(limit)
    # Isolate the workspace estimates from RSS changes during JAX compilation.
    monkeypatch.setattr(budget, "remaining", lambda stage: limit)
    arrays = CaseArrays({})

    with build_mesh(1):
        matrices = [RowCSR.from_blocks(2 * n, [matrix[a:b]]) for a, b in zip(cuts[:-1], cuts[1:])]
        with pytest.raises(MemoryError, match=f"Limiter {direction} exchange routes"):
            _limiter(arrays, matrices, cuts, budget)

    assert path(0, "limiter/entries") in arrays.arrays
    assert (path(0, "limiter/forward/slots") in arrays.arrays) == (direction == "reverse")
    assert path(1, "limiter/reverse/slots") not in arrays.arrays


def test_mms_reference_loads_original_wall_observations(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from drbx.fci_nodal.case import reference
    from drbx.fci_nodal.operators.parallel.case_sparse import path, write_ids

    settings = {"layout": "test"}
    sources = {"vessel": "test vessel", "makegrid": "test field"}
    options = SimpleNamespace(metric=object(), perpendicular=object(), memory_budget_bytes=None)
    metadata = dict(resolution=16, eta_planes=16, owner_plane_offsets=[0, 8, 16],
                    scientific_settings=settings, sources=sources, fitted_field_sha256="test fit")
    ids = np.array([2, 3, 5])
    observations = np.arange(12, dtype=np.float64).reshape(3, 4)
    with CaseWriter(tmp_path / "case.nc", metadata) as writer:
        write_ids(writer, path(1, "layout/hit_ids"), ids)
        writer.write(path(1, "parallel/wall_hits/mms_coordinates"), observations)
    fields = SimpleNamespace(evaluator=object(), provider=object())
    monkeypatch.setattr(reference, "settings", lambda _: settings)
    monkeypatch.setattr(reference, "source_hashes", lambda _: sources)
    monkeypatch.setattr(reference, "field_identity", lambda *_: "test field")
    monkeypatch.setattr(reference, "available_budget", lambda _: 2**30)
    monkeypatch.setattr(reference, "checkpoint_fields", lambda *_args, **_kwargs: fields)
    monkeypatch.setattr(reference, "build_polygon", lambda **_: pytest.fail("Ray replay should be skipped"))

    evaluator, _, slabs, read_hits = reference.mms_reference(options, tmp_path, (1,))
    assert evaluator is fields.evaluator
    assert slabs.owners == (1,)
    actual_ids, actual_observations = read_hits(1)
    np.testing.assert_array_equal(actual_ids, ids)
    np.testing.assert_array_equal(actual_observations, observations)
