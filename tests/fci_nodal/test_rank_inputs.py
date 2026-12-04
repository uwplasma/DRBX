"""Compact storage reconstructs sparse routes for the owners on this process."""
from types import SimpleNamespace
import jax
from jax.sharding import Mesh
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


def test_destination_owner_transpose_canonical_across_batches(tmp_path,monkeypatch):
    from drbx.fci_nodal.case import _nodal_transpose
    # Unequal owners, empty rows, and several incoming entries for a destination
    # in different source batches exercise both destination counts and cursors.
    C = sparse.csr_matrix([[0.,2.,0.,-1.,0.], [0.,0.,0.,0.,0.], [2.,3.,1.,4.,5.],
                           [0.,0.,0.,0.,-2.], [-3.,2.,3.,0.,0.]])
    K = C.copy()
    K.data = np.arange(1, C.nnz+1, dtype=float)
    mass = np.array([7.,13.,29.,17.,11.])
    cuts = (0,2,5)
    parallel = [dict(C=C[a:b],K_N=K[a:b],H=mass[a:b]) for a,b in zip(cuts[:-1],cuts[1:])]
    filename = tmp_path/"case.nc"
    budget = BuildBudget(1800)
    monkeypatch.setattr(budget, "remaining", lambda stage: budget.limit)
    chosen = []
    owner_rows = _nodal_transpose._owner_rows
    def record_batch(*args):
        chosen.append(args[-1])
        return owner_rows(*args)
    monkeypatch.setattr(_nodal_transpose, "_owner_rows", record_batch)
    with CaseWriter(filename) as writer:
        _nodal_transpose.write_nodal_transposes(writer,parallel,cuts,{},budget,0)
    assert 1 <= max(chosen) < max(q["C"].nnz for q in parallel)
    with CaseReader(filename) as reader:
        for name, matrix in (("CT", C), ("BT", sparse.diags(1/mass) @ K)):
            expected = matrix.T.tocsr()
            expected.sort_indices()
            for owner,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
                stored = read_csr(reader,"parallel/nodal/"+name,owner,5)
                for field in ("indptr","indices","data"):
                    np.testing.assert_array_equal(getattr(stored,field),getattr(expected[a:b],field))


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
        owners.append(dict(K_N=K[a:b],Rwall=R[hits],wall=wall[hits],area_ratio=ratio[hits],
                           blocks=[(np.arange(2),np.eye(2),np.arange(2))]))
    filename = tmp_path/"case.nc"
    with CaseWriter(filename) as writer:
        patterns = {}
        write_matrix(writer,"parallel/nodal/stiffness",[o["K_N"] for o in owners],cuts,patterns=patterns)
        _write_dirichlet(writer,owners,cuts,2,patterns,BuildBudget(1<<20),0)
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
