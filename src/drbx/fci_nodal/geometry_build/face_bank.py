"""A bounded, row-sharded view of one physical face interface."""
from contextlib import contextmanager
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


@partial(jax.jit, static_argnames=("columns","slices"))
def _project_owners(blocks, columns, slices):
    # Fuse the slice/cast on each contributing device. Only integer owner
    # columns leave a producer, even if its original block is split.
    return jnp.concatenate([block[a:b,:columns].astype(jnp.int64)
                            for block,(a,b) in zip(blocks,slices,strict=True)])


def block_owners(blocks, columns, row_limit):
    """Read original device blocks once in canonical windows of bounded size."""
    if row_limit <= 0:
        raise ValueError("A topology window must contain at least one row")
    start = 0
    window = []
    count = 0

    def flush():
        groups = {}
        for offset,block,a,b in window:
            # RowBlocks accepts NumPy buffers for standalone work. Production
            # geometry blocks are single-device shards.
            device = None if isinstance(block,np.ndarray) else block.sharding
            groups.setdefault(device,[]).append((offset,block,a,b))
        output = np.empty((count,columns),np.int64)
        for device,group in groups.items():
            if device is None:
                for offset,block,a,b in group:
                    output[offset:offset+b-a] = block[a:b,:columns]
            else:
                data = tuple(block for _,block,_,_ in group)
                spans = tuple((a,b) for _,_,a,b in group)
                owners = np.asarray(_project_owners(data,columns,spans))
                cursor = 0
                for offset,_,a,b in group:
                    length = b-a
                    output[offset:offset+length] = owners[cursor:cursor+length]
                    cursor += length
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
    """Concatenate once per owner and split only where canonical stripes cross a block."""
    width = (count + mesh.size - 1)//mesh.size
    ends = np.r_[0,np.cumsum([len(block) for block in blocks])]
    parts = []
    for i,device in enumerate(mesh.devices.flat):
        lo,hi = min(i*width,count), min((i+1)*width,count)
        chunks = []
        first = np.searchsorted(ends,lo,side="right")-1
        last = np.searchsorted(ends,hi,side="left")
        for k in range(first,last):
            a,b = int(max(lo,ends[k])-ends[k]), int(min(hi,ends[k+1])-ends[k])
            rows = blocks[k]
            if a or b < len(rows):
                rows = rows[a:b]
            chunks.append(jax.device_put(rows,device))
        if hi-lo < width:
            last_row = jax.device_put(blocks[-1][-1:],device)
            chunks.append(jnp.broadcast_to(last_row,(width-(hi-lo),11)))
        parts.append(chunks[0] if len(chunks)==1 else jnp.concatenate(chunks))
    return jax.make_array_from_single_device_arrays((mesh.size*width,11),
                NamedSharding(mesh,P("work")),parts)


def interface_view(geometry, ids, budget, retained):
    """Prefer the original reader if the working interface or pack scratch cannot fit."""
    if not hasattr(geometry,"interface_blocks") or geometry.mesh is None or not len(ids):
        return geometry
    ids = np.asarray(ids,np.int64)
    if np.any(np.diff(ids)<=0):
        ids = np.unique(ids)
    mesh = geometry.mesh
    count = mesh.size*((len(ids)+mesh.size-1)//mesh.size)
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
            return self.rows[:,columns]
        local = np.searchsorted(self.ids,ids)
        if np.any(local==len(self.ids)) or np.any(self.ids[local]!=ids):
            raise IndexError("Face ordinal outside the current interface")
        return gather_rows(self.rows, local, columns, self.budget, self.retained)


def gather_rows(rows, local, columns, budget, retained):
    """Exchange bounded packets of selected rows from a contiguous, row-sharded array."""
    mesh = rows.sharding.mesh
    sharding = rows.sharding
    d = mesh.size
    n = d*((len(local)+d-1)//d)
    # Integer planning, sharded output, and padded source/destination packet.
    base = n*(48 + 2*len(columns)*8)
    per_slot = d*d*(8 + 2*len(columns)*8)
    room = min(budget.remaining("Face row exchange"),budget.limit-retained)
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
    return output
