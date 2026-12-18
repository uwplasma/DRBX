"""Canonical packed interfaces and their low-memory bounded-reader fallback."""
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from drbx.fci_nodal.build_mesh import build_mesh
from drbx.fci_nodal.case.budget import BuildBudget
from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec
from drbx.fci_nodal.geometry_build.face_bank import InterfaceFaces,interface_view,with_interface
from drbx.fci_nodal.geometry_build.indexed import IndexedGeometry,RowBlocks
from drbx.fci_nodal.operator_build.parallel.assemble_joint import PeriodicPolygonFaces
from tests.fci_nodal.support.backend import enable_x64

@pytest.fixture(autouse=True)
def _build_precision():
    with enable_x64():
        yield

def fixture(mesh,periodic):
    def blocks(counts,offset):
        pieces=[]
        for i,n in enumerate(counts):
            a=np.arange(offset,offset+11*n,dtype=float).reshape(n,11)
            a[:,:2]=a[:,:2].astype(int)%7
            a[:,4]=np.linspace(-.4,2*np.pi+.2,n)
            pieces.append(jax.device_put(a,mesh.devices.flat[(1+i)%mesh.size]))
            offset+=11*n
        return pieces
    p=blocks([4,3],100); bulk=[RowBlocks(blocks([3,5,3],500),11),RowBlocks(blocks([2,6],900),11)]
    context=SimpleNamespace(copies=2,period_angle=np.pi,gu=SimpleNamespace(P=7),N=4,NP=2)
    poly=PeriodicPolygonFaces(p,context) if periodic else RowBlocks(p,11)
    opts=SimpleNamespace(resolution=16,planes=4,field_periods=2,symmetry='nfp',field_filter=EtaFilterSpec())
    return IndexedGeometry(opts,7,poly,np.empty((0,10)),bulk)

@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("devices", [1, 2])
def test_sparse_reads_match_canonical_geometry(periodic, devices):
    if devices > len(jax.local_devices(backend="cpu")):
        pytest.skip("Requires two logical CPU devices")
    with build_mesh(devices) as mesh:
        g=fixture(mesh,periodic)
        rng=np.random.default_rng(3)
        for plane in range(4):
            k=plane%2; turn=plane//2; bulk_start=g._starts[k]+turn*len(g._source[k])
            poly=np.array([0,2,4,5])+(7*turn if periodic else 0)
            domain=np.r_[poly,bulk_start+np.arange(len(g._source[k]))]
            view=interface_view(g,domain,BuildBudget(4<<30),0)
            assert isinstance(view,InterfaceFaces)
            for chosen in (domain,domain[-1:],domain[1:8],rng.choice(domain,31),domain[:0]):
                for columns in ((0,1,4),(10,2,0,4,3,9,2),tuple(range(11))):
                    a=view.take_columns('faces',chosen,columns)
                    b=g.take_columns('faces',chosen,columns)
                    np.testing.assert_array_equal(a,b)
                    assert len(a.devices())==devices
                np.testing.assert_array_equal(view.take('face_splice_provenance',chosen),
                                              g.take('face_splice_provenance',chosen))
            with pytest.raises(IndexError):
                view.take_columns('faces',np.array([domain[-1]+1000]),(3,))

def test_fallback_and_small_packets():
    devices = min(2,len(jax.local_devices(backend="cpu")))
    with build_mesh(devices) as mesh:
        g=fixture(mesh,False)
        domain=np.arange(g._starts[0],g._starts[0]+11)
        assert interface_view(g,domain[:0],BuildBudget(1<<20),0) is g
        assert interface_view(g,domain,BuildBudget(200),0) is g
        multi=np.array([g._starts[0],g._starts[1]])
        assert interface_view(g,multi,BuildBudget(2<<20),0) is g
        seen=[]
        def probe(reader,held):
            seen.append(type(reader))
            if isinstance(reader,InterfaceFaces):
                raise MemoryError("Space needed for the numerical moment")
            return reader is g
        assert with_interface(g,domain,BuildBudget(4<<30),0,probe)
        assert seen==[InterfaceFaces,IndexedGeometry]
        view=interface_view(g,domain,BuildBudget(4<<30),0)
        # Artificially tight available workspace splits requests to the same
        # source repeatedly, exercising out-of-range scatter padding on every pass.
        class Limit:
            limit=1<<29
            def remaining(self,stage):return 16*(48+2*8)+devices**2*(8+2*8)
            def require(self,workspace,stage,retained):assert workspace<=self.remaining(stage)
        view.budget=Limit()
        ids=domain[[0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3]]
        np.testing.assert_array_equal(view.take_columns('faces',ids,(10,)),g.take_columns('faces',ids,(10,)))

@pytest.mark.parametrize("periodic", [False, True])
def test_owner_windows_visit_raw_blocks_and_rebuild_virtual_ordinals(periodic):
    with build_mesh(min(2,len(jax.local_devices(backend="cpu")))) as mesh:
        g = fixture(mesh,periodic)
        for name in ("faces","wall"):
            keys = {}
            for start,block in g.owner_windows(name,rows=3):
                assert len(block) <= 3 and block.dtype == np.int64
                for j,row in enumerate(block):
                    assert start+j not in keys
                    keys[start+j] = row
            if name == "wall":
                assert not keys
                continue
            ids = np.array(sorted(keys),dtype=np.int64)
            wanted = np.concatenate([np.arange(a,b) for a,b in g.source_face_ranges(3)])
            np.testing.assert_array_equal(ids,wanted)
            np.testing.assert_array_equal(np.stack([keys[k] for k in ids]),
                                          np.asarray(g.take_columns(name,ids,(0,1)))[:len(ids)])


def test_bucketed_exchange_keeps_prefix_across_stripe_boundaries():
    from drbx.fci_nodal.geometry_build.face_bank import _capacity, _pack, gather_rows

    devices = min(2, len(jax.local_devices(backend="cpu")))
    with build_mesh(devices) as mesh:
        source = np.arange(173*11, dtype=float).reshape(173, 11)
        chunks = np.split(source, [2, 87, 100])
        rows = _pack(chunks, len(source), mesh)
        assert len(rows) == _capacity(173, devices) > len(source)
        np.testing.assert_array_equal(np.asarray(rows)[:173], source)
        # Repeated, nonmonotone requests cross both the original and the
        # padded source boundaries. Include the padded final output shard.
        ids = np.resize([172, 87, 95, 96, 0, 40, 87, 42], 133)
        columns = (5, 1, 5)
        for count in (131, 133):
            out = gather_rows(rows, ids[:count], columns, BuildBudget(1 << 26), 0)
            expected = np.pad(ids[:count], (0, -count % devices), mode="edge")
            np.testing.assert_array_equal(out, source[expected][:, columns])
            assert len(out.addressable_shards) == devices
