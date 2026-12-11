"""Rank-local P input loading, halo setup, and replicated metadata agreement."""
import hashlib

import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import jax.numpy as jnp
import numpy as np

from ..operators.nodal.sbp_laplacian_plan import LaplacianMetric
from ..operators.perp import sbp_owner as sbp
from ..operators.nodal.nodal_plan import NodalMetric
from .owner_route_store import addressable


def sbp_slices(mesh, slabs, metrics, setups):
    """Exchange only the two neighboring metric planes required by each SBP slice."""
    from ..operators.parallel.owner_routes import owner_array
    owners = addressable(mesh)
    spec = P(sbp.AXIS)
    def extend(values):
        pieces = {p:np.pad(v, [(0,slabs.capacity-len(v))]+[(0,0)]*(v.ndim-1),mode="edge")
                  for p,v in values.items()}
        return owner_array(mesh,pieces,packed=True)
    def exchange(*xs):
        return tuple(sbp.exchange_owner_halo(x[0],sbp.PLAN_HALO,slabs)[None] for x in xs)
    mapped = jax.jit(jax.shard_map(exchange,mesh=mesh,in_specs=(spec,)*4,out_specs=(spec,)*4,check_vma=False))
    inputs = [extend({p:metrics[p][k] for p,_ in owners}) for k in ("A","jac","ginv_u")]
    inputs.append(extend({p:setups[p]["aee_h"] for p,_ in owners}))
    shards = [{s.device:s.data for s in array.addressable_shards} for array in mapped(*inputs)]
    result = {}
    for p,d in owners:
        end = slabs.counts[p]+2*sbp.PLAN_HALO
        windows = [np.asarray(m[d])[0,:end] for m in shards]
        nodal = NodalMetric(*(metrics[p][k] for k in ("h","jac","B","K")))
        setup = setups[p]
        result[p] = sbp.OwnerSBPSlice(nodal,LaplacianMetric(*windows[:3]),windows[3],
                      setup["tau"],setup["tau_w"],setup["ge_diag"],setup["rings_per_block"])
    return result


def verify_replicas(mesh, tree, *, metadata):
    """Compare one 32-byte digest per rank, with scalar success on each rank."""
    h = hashlib.sha256(repr(metadata).encode())
    for value in jax.tree.leaves(tree):
        if isinstance(value,jax.Array) and value.sharding.is_fully_replicated:
            a = np.asarray(value.addressable_data(0))
            h.update(repr((a.shape,a.dtype.str)).encode())
            h.update(a.tobytes())
    _,device = addressable(mesh)[0]
    local = jax.device_put(np.frombuffer(h.digest(),dtype=np.uint8)[None],device)
    spec = P(sbp.AXIS)
    placed = jax.make_array_from_single_device_arrays(
        (mesh.size,32),NamedSharding(mesh,spec),[local])
    def same(x):
        return jnp.all(jax.lax.pmin(x,sbp.AXIS)==jax.lax.pmax(x,sbp.AXIS))
    check = jax.jit(jax.shard_map(same,mesh=mesh,in_specs=spec,out_specs=P(),check_vma=False))
    if not bool(check(placed).addressable_data(0)):
        raise ValueError('Replicated owner templates, scalars or settings differ across ranks')
