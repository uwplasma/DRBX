"""A bounded, row-sharded view of one physical face interface."""
from contextlib import contextmanager
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


def _capacity(count, devices):
    """Round the physical stripe to a small set of widths with at most 1/8 extra."""
    width = (int(count) + devices - 1) // devices
    tile = 1 << max(0, (width - 1).bit_length() - 4)
    return devices * ((width + tile - 1) // tile) * tile


def _trim(rows, count):
    """Return the requested mesh-aligned prefix without compiling a variable slice."""
    if len(rows) == count:
        return rows
    mesh = rows.sharding.mesh
    # Repartition the contiguous prefix. Trimming each shard independently
    # would drop live rows in the middle of the interface.
    blocks = [s.data for s in sorted(rows.addressable_shards, key=lambda s: s.index[0].start or 0)]
    return _stripes(blocks, count, mesh, count)


def block_owners(blocks, columns, row_limit):
    """Read original device blocks once in canonical windows of bounded size."""
    if row_limit <= 0:
        raise ValueError("A topology window must contain at least one row")
    start = 0
    window = []
    count = 0

    def flush():
        output = np.empty((count, columns), np.int64)
        for offset, block, a, b in window:
            output[offset:offset+b-a] = np.asarray(block)[a:b, :columns]
        return output

    for block in blocks:
        a = 0
        while a < len(block):
            b = min(len(block),a+row_limit-count)
            window.append((count,block,a,b))
            count += b-a
            a = b
            if count == row_limit:
                yield start,flush()
                start += count
                count = 0
                window = []
    if count:
        yield start,flush()


@lru_cache(maxsize=16)
def _correct_bulk(mesh):
    def correct(rows, polygon_count, owner_offsets, angle_offset):
        index = jax.lax.axis_index("work")*len(rows) + jnp.arange(len(rows))
        bulk = index >= polygon_count
        owners = rows[:, :2] + jnp.where(bulk[:, None],owner_offsets,0)
        angle = jnp.where(bulk,(rows[:, 4]+angle_offset) % (2*jnp.pi),rows[:, 4])
        return rows.at[:, :2].set(owners).at[:, 4].set(angle)
    return jax.jit(jax.shard_map(correct,mesh=mesh,in_specs=(P("work"),P(),P(),P()),
                                 out_specs=P("work")))


@lru_cache(maxsize=128)
def _exchange(mesh, columns):
    def exchange(rows, output, requests, slots):
        payload = rows[requests[..., None],jnp.asarray(columns)]
        received = jax.lax.all_to_all(payload,"work",split_axis=0,concat_axis=0)
        return output.at[slots.ravel()].set(received.reshape(-1,len(columns)),mode="drop")
    fn = jax.shard_map(exchange,mesh=mesh,in_specs=(P("work"),)*4,out_specs=P("work"))
    return jax.jit(fn,donate_argnums=(1,))


def _pack(blocks, count, mesh):
    return _stripes(blocks, count, mesh, _capacity(count, mesh.size))


def _stripes(blocks, count, mesh, capacity):
    """Pack in canonical order, with padding only at the end of the last live stripe."""
    width = capacity // mesh.size
    ends = np.r_[0, np.cumsum([len(block) for block in blocks])]
    parts = []
    for i, device in enumerate(mesh.devices.flat):
        lo, hi = min(i*width, count), min((i+1)*width, count)
        out = np.empty((width, blocks[0].shape[1]), dtype=blocks[0].dtype)
        first = np.searchsorted(ends, lo, side="right") - 1
        last = np.searchsorted(ends, hi, side="left")
        for k in range(first, last):
            a, b = max(lo, ends[k]), min(hi, ends[k+1])
            out[a-lo:b-lo] = np.asarray(blocks[k])[a-ends[k]:b-ends[k]]
        if hi-lo < width:
            out[hi-lo:] = np.asarray(blocks[-1])[-1]
        parts.append(jax.device_put(out, device))
    return jax.make_array_from_single_device_arrays((capacity, blocks[0].shape[1]),
                NamedSharding(mesh, P("work")), parts)


def interface_view(geometry, ids, budget, retained):
    """Prefer the original reader if the working interface or pack scratch cannot fit."""
    if not hasattr(geometry,"interface_blocks") or geometry.mesh is None or not len(ids):
        return geometry
    ids = np.asarray(ids,np.int64)
    if np.any(np.diff(ids)<=0):
        ids = np.unique(ids)
    mesh = geometry.mesh
    count = _capacity(len(ids), mesh.size)
    peak = 4*count*11*8 + 64*len(ids)
    room = min(budget.remaining("Face interface packing"),budget.limit-retained)
    if peak > room:
        return geometry
    description = geometry.interface_blocks(ids)
    if description is None:
        return geometry
    blocks,npoly,polygon_end,owner_offsets,angle_offset = description
    raw = _pack(blocks,len(ids),mesh)
    if npoly != len(ids):
        raw = _correct_bulk(mesh)(raw,np.int64(npoly),np.asarray(owner_offsets,np.int64),
                                  np.float64(angle_offset))
    raw.block_until_ready()
    return InterfaceFaces(ids,raw,mesh,polygon_end,budget,retained)


def with_interface(geometry, ids, budget, retained, compute):
    """A memory-constrained stage can retry the geometry's original bounded reader."""
    view = interface_view(geometry,ids,budget,retained)
    if view is not geometry:
        try:
            return compute(view,retained+view.nbytes)
        except MemoryError:
            # The fit/group size, known only after reading the interface, can
            # require the memory held by this optional bank.
            pass
        del view
    return compute(geometry,retained)


class InterfaceFaces:
    def __init__(self, ids, rows, mesh, polygon_end, budget, retained):
        self.ids,self.rows,self.mesh = ids,rows,mesh
        self.polygon_end,self.budget = polygon_end,budget
        self.nbytes = rows.nbytes + ids.nbytes
        self.retained = retained + self.nbytes

    @contextmanager
    def reserve(self, nbytes):
        self.retained += nbytes
        try:
            yield
        finally:
            self.retained -= nbytes

    def take(self, name, ids):
        if name != "face_splice_provenance":
            raise ValueError("Use the column reader for numerical face rows")
        return (np.asarray(ids) >= self.polygon_end).astype(np.uint8)

    def take_columns(self, name, ids, columns):
        columns = tuple(map(int,columns))
        if name!="faces" or any(c<0 or c>=11 for c in columns):
            raise ValueError("Invalid face columns")
        ids = np.asarray(ids,np.int64)
        if ids.ndim != 1:
            raise ValueError("Expected flat canonical face ordinals")
        sharding = self.rows.sharding
        if not len(ids) or not columns:
            n = self.mesh.size*((len(ids)+self.mesh.size-1)//self.mesh.size)
            return jnp.empty((n,len(columns)),jnp.float64,device=sharding)
        if np.array_equal(ids,self.ids):
            n = self.mesh.size*((len(ids)+self.mesh.size-1)//self.mesh.size)
            return _trim(self.rows[:,columns], n)
        local = np.searchsorted(self.ids,ids)
        if np.any(local==len(self.ids)) or np.any(self.ids[local]!=ids):
            raise IndexError("Face ordinal outside the current interface")
        return gather_rows(self.rows, local, columns, self.budget, self.retained)


def gather_rows(rows, local, columns, budget, retained):
    """Exchange bounded packets of selected rows from a contiguous, row-sharded array."""
    mesh = rows.sharding.mesh
    sharding = rows.sharding
    d = mesh.size
    count = d*((len(local)+d-1)//d)
    n = _capacity(count, d)
    # Integer planning, sharded output, and padded source/destination packet.
    base = n*(48 + 2*len(columns)*8)
    per_slot = d*d*(8 + 2*len(columns)*8)
    room = min(budget.remaining("Face row exchange"),budget.limit-retained)
    if base + per_slot > room:
        n = count
        base = n*(48 + 2*len(columns)*8)
    budget.require(base+per_slot,"Face row exchange",retained=retained)
    local_rows = len(rows) // d
    points = np.pad(local,(0,n-len(local)),mode="edge").reshape(d,-1)
    sources = points//local_rows
    positions = [[np.flatnonzero(source==s) for s in range(d)] for source in sources]
    largest = max(len(group) for groups in positions for group in groups)
    slots = min(1 << (largest-1).bit_length(),
                1 << (int(max(per_slot,min(64<<20,room-base))//per_slot).bit_length()-1))
    width = points.shape[1]
    output = jnp.zeros((n,len(columns)),jnp.float64,device=sharding)
    for begin in range(0,largest,slots):
        take = np.zeros((d,d,slots),np.int32)
        put = np.full_like(take,width)
        for dest,groups in enumerate(positions):
            for src,group in enumerate(groups):
                ix = group[begin:begin+slots]
                take[src,dest,:len(ix)] = points[dest,ix]-src*local_rows
                put[dest,src,:len(ix)] = ix
        take = jax.device_put(take.reshape(d*d,slots),sharding)
        put = jax.device_put(put.reshape(d*d,slots),sharding)
        output = _exchange(mesh,columns)(rows,output,take,put)
    return _trim(output, count)
