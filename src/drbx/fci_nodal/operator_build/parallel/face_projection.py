"""Project face measures into the sparse nodal operators on the build mesh.

The two cubic interpolation polynomials have ten terms on each owner. A
pair of owners therefore needs only two 20-by-20 moments and one first
moment, regardless of the number of faces or the number of stencil nodes.
"""
from collections import defaultdict
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from scipy import sparse

from ...build_mesh import current_mesh, local_prefix
from ...geometry_build.face_bank import with_interface
from ...operators.parallel.weights import POWERS
from .row_csr import RowCSR
from .vectors import DeviceVector


def _power_capacity(n):
    return 1 << max(0, int(n-1).bit_length())


def _placed(array, mesh):
    if mesh is None:
        return jnp.asarray(array)
    return jax.device_put(array, NamedSharding(mesh, P("work")))


def _compile(fn, mesh, inputs, outputs):
    if mesh is not None:
        fn = jax.shard_map(fn, mesh=mesh, in_specs=(P("work"),)*inputs,
                           out_specs=(P("work"),)*outputs, check_vma=False)
    return jax.jit(fn)


@lru_cache(maxsize=8)
def _moments(mesh, resolution):
    def kernel(faces, centers, count):
        # Bounded arrays have [pairs, sites, side, coordinate] before projection.
        foot = faces[..., :4].reshape(*faces.shape[:2], 2, 2)
        xy = (foot - centers[:, None]) * resolution
        basis = jnp.stack([jnp.ones_like(xy[..., 0]),
                           *(xy[..., 0]**a * xy[..., 1]**b for a, b in POWERS)], axis=-1)
        basis = basis.reshape(*basis.shape[:2], -1)
        ell = faces[..., 4]
        flux = jnp.where(jnp.arange(ell.shape[1]) < count[:, None], faces[..., 5], 0.)
        transpose = jnp.swapaxes(basis, 1, 2)
        k = transpose @ (basis * (flux/ell)[..., None])
        c = transpose @ (basis * flux[..., None])
        h = (transpose @ (flux * ell)[..., None])[..., 0]
        return (jnp.concatenate((k.reshape(len(k),-1),c.reshape(len(c),-1),h),axis=1),)
    return _compile(kernel, mesh, 3, 1)


def take_columns(geometry, name, ids, columns):
    if hasattr(geometry, "take_columns"):
        return geometry.take_columns(name, ids, columns)
    return geometry.take(name, ids)[:, columns]


def _groups(geom, ids, table, owners=None):
    """Group by the exact two owners, retaining source ordinal as the last key."""
    if owners is None:
        owners = np.asarray(take_columns(geom,"faces",ids,(0,1)), dtype=np.int64)[:len(ids)]
    order = np.lexsort((ids, owners[:, 1], owners[:, 0]))
    ordered = owners[order]
    offsets = np.r_[0, np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)) + 1, len(ids)]
    pairs = ordered[offsets[:-1]]
    keys = table.index[pairs % table.layout.period_nodes]
    if np.any(keys < 0):
        raise ValueError("Missing owner pair fit")
    return ids[order], offsets, pairs, keys


class _MomentBank:
    """Store pair moments in their producing device buffers and route requested pairs."""

    def __init__(self, count):
        self.tiles = []
        self.route = np.empty((count, 2), np.int32)

    def add(self, groups, values):
        for shard in values.addressable_shards:
            section = shard.index[0]
            lo = section.start or 0
            hi = min(section.stop or len(groups), len(groups))
            if hi <= lo:
                continue
            self.route[groups[lo:hi],0] = len(self.tiles)
            self.route[groups[lo:hi],1] = np.arange(hi-lo)
            self.tiles.append(shard.data)

    def distribute(self, devices, groups, capacity, budget, retained):
        """Route a bounded packet of pair records from each producer to its consumers."""
        mesh = current_mesh()
        count = len(devices)
        numbers = {device:i for i,device in enumerate(devices)}
        lengths = np.zeros(count,np.int64)
        sources,starts = [],[]
        for tile in self.tiles:
            source = numbers[tile.device]
            sources.append(source)
            starts.append(int(lengths[source]))
            lengths[source] += len(tile)
        source_capacity = _power_capacity(lengths.max())
        record_width = self.tiles[0].shape[1]
        buffers = [jnp.zeros((source_capacity,record_width),jnp.float64,device=d) for d in devices]
        for tile,source,start in zip(self.tiles,sources,starts,strict=True):
            buffers[source] = _append_tile(buffers[source],tile,np.int32(start))
        self.tiles.clear()
        source = np.asarray(sources)[self.route[:,0]]
        offset = np.asarray(starts)[self.route[:,0]] + self.route[:,1]
        requests = []
        max_rows = 0
        for dest,needed in enumerate(groups):
            per_source = []
            for src in range(count):
                positions = np.flatnonzero(source[needed]==src)
                per_source.append((offset[needed[positions]],positions))
                max_rows = max(max_rows,len(positions))
            requests.append(per_source)
        bank = _joined(buffers,mesh)
        out = _joined([jnp.zeros((capacity,record_width),jnp.float64,device=d) for d in devices],mesh)
        # Bound all-to-all staging independently of the number of groups and
        # devices. A destination padding slot falls outside its local bank.
        per_row = count**2 * (16*record_width+8)
        available = min(128<<20,budget.remaining("Face moment exchange"),budget.limit-retained)
        budget.require(per_row,"Face moment exchange",retained=retained)
        packet = min(_power_capacity(max_rows),1<<(max(1,available//per_row).bit_length()-1))
        for lo in range(0,max_rows,packet):
            take = np.zeros((count,count,packet),np.int32)
            put = np.full_like(take,capacity)
            for dest,group in enumerate(requests):
                for src,(indices,positions) in enumerate(group):
                    at = indices[lo:lo+packet]
                    take[src,dest,:len(at)] = at
                    put[dest,src,:len(at)] = positions[lo:lo+packet]
            shape = (count*count,packet)
            out = _exchange(mesh)(bank,out,_placed(take.reshape(shape),mesh),_placed(put.reshape(shape),mesh))
        return out


@jax.jit
def _append_tile(buffer, tile, start):
    return jax.lax.dynamic_update_slice_in_dim(buffer,tile,start,axis=0)


@lru_cache(maxsize=8)
def _exchange(mesh):
    def move(bank, target, indices, slots):
        records = bank[indices]
        if mesh is not None:
            records = jax.lax.all_to_all(records,"work",split_axis=0,concat_axis=0)
        return target.at[slots.ravel()].set(records.reshape(-1,bank.shape[-1]),mode="drop")
    if mesh is not None:
        move = jax.shard_map(move,mesh=mesh,in_specs=(P("work"),)*4,out_specs=P("work"))
    return jax.jit(move,donate_argnums=(1,))


def _make_bank(geom, ids, table, budget, retained, owners=None):
    mesh = current_mesh()
    devices = mesh.size if mesh is not None else 1
    budget.require(96*len(ids),"Face pair owner routing",retained=retained)
    ordered, offsets, pairs, keys = _groups(geom, ids, table, owners)
    sizes = np.diff(offsets)
    # At most one partially filled mesh batch per size class; pair moments and
    # canonical routing metadata stay resident through assembly of this interface.
    widths = np.array([_power_capacity(n) for n in sizes])
    # Round each final batch up to a power of two per participating device.
    moment_bytes = 820*8*sum(devices*_power_capacity((n+devices-1)//devices)
                             for n in np.unique(widths,return_counts=True)[1])
    budget.require(moment_bytes,"Face pair moment bank",retained=retained)
    resident = retained+moment_bytes+ordered.nbytes+offsets.nbytes+keys.nbytes+pairs.nbytes
    bank = _MomentBank(len(keys))
    for width in np.unique(widths):
        groups = np.flatnonzero(widths == width)
        available = min(budget.remaining("Face pair moments"),budget.limit-resident)
        per_pair = int(width)*512+820*8
        budget.require(per_pair,"One complete face pair",retained=resident)
        # Exceptionally long groups can use one existing device if padding the
        # entire mesh to that length would exceed the caller's memory budget.
        active = devices if devices*per_pair <= available else 1
        local_mesh = mesh if active == devices else None
        per_device = min(64, max(1,2048//int(width)), max(1,available//(active*per_pair)))
        max_batch = active*(1 << (int(per_device).bit_length()-1))
        for start in range(0, len(groups), max_batch):
            real = groups[start:start+max_batch]
            capacity = active * _power_capacity((len(real) + active - 1) // active)
            group = np.pad(real, (0, capacity-len(real)), mode="edge")
            n = sizes[group]
            pos = offsets[group, None] + np.minimum(np.arange(width), n[:, None]-1)
            faces = take_columns(geom,"faces",ordered[pos.ravel()],(5,6,7,8,9,10))[:pos.size].reshape(capacity,width,6)
            centers = table.center[keys[group]]
            if active != devices:
                target = mesh.devices.flat[int(real[0])%devices]
                faces,centers,n = (jax.device_put(x,target) for x in (faces,centers,n))
            values = _moments(local_mesh,table.N)(_placed(faces,local_mesh),_placed(centers,local_mesh),
                                                  _placed(n.astype(np.int32),local_mesh))
            bank.add(real, values[0])
    return bank, pairs, keys


def _fit_columns(table, keys, pair, plane_order):
    local = np.arange(table.width)
    columns = table.ids[keys] + np.searchsorted(plane_order, pair // table.P)[..., None] * table.P
    ncol = table.ncol[keys]
    return np.where(local < ncol[..., None], columns, 0).astype(np.int32)


def _row_keys(ptr, columns):
    rows = np.repeat(np.arange(len(ptr)-1, dtype=np.int64), np.diff(np.asarray(ptr)))
    return (rows << 32) | np.asarray(columns, dtype=np.int64)


@jax.jit
def _coalesce(keys, weights, row_offsets):
    # The final padded key sorts after every real row/column. Group equal keys
    # before filtering cancellations so retained CSR indices stay canonical.
    sentinel = jnp.iinfo(jnp.int64).max
    keys, weights = jax.lax.sort_key_val(keys, weights)
    starts = jnp.r_[True, keys[1:] != keys[:-1]]
    segment = jnp.cumsum(starts, dtype=jnp.int32)-1
    totals = jnp.zeros_like(weights).at[segment].add(weights)
    keep = starts & (keys != sentinel) & (totals[segment] != 0)
    pos = jnp.nonzero(keep, size=len(keys), fill_value=0)[0]
    count = jnp.sum(keep, dtype=jnp.int32)
    live = jnp.arange(len(keys)) < count
    sorted_rows = jnp.where(live, keys[pos] >> 32, sentinel)
    ptr = jnp.searchsorted(sorted_rows, row_offsets)
    return ptr, keys[pos].astype(jnp.int32), totals[segment[pos]], count


def _sum_parts(parts, nrows, device):
    """Put irregular windows into one fixed-capacity owner sort."""
    count = sum(len(cols) for _, cols, _ in parts)
    capacity = _power_capacity(count)
    integers = np.full(capacity, np.iinfo(np.int64).max, dtype=np.int64)
    weights = np.zeros(capacity)
    start = 0
    for ptr, cols, values in parts:
        end = start + len(cols)
        integers[start:end] = _row_keys(ptr, cols)
        weights[start:end] = np.asarray(values)
        start = end
    integers, weights = jax.device_put((integers, weights), device)
    ptr,cols,values,nnz = _coalesce(integers,weights,jnp.arange(nrows+1,device=device))
    stop = int(nnz)
    return ptr, local_prefix(cols, stop), local_prefix(values, stop)


def operator_period(geometry, layout, table):
    """Reuse only generated rotations with the same physical fit at every node."""
    period = getattr(geometry, 'face_period_planes', layout.eta_planes)
    if period == layout.eta_planes:
        return period
    indices = np.arange(layout.P*layout.eta_planes) % layout.period_nodes
    variants = table.index[indices].reshape(-1, period*layout.P)
    return period if np.all(variants == variants[0]) else layout.eta_planes


def _rotate_columns(window, plane, layout):
    ptr, relative, values = window
    cols = (np.asarray(relative, np.int64) + (plane - 1)*layout.P) % layout.nodes
    device = next(iter(values.devices()))
    if plane in (0, layout.eta_planes-1) and len(cols):
        # Wrapping the first/last plane moves the periodic neighbors across the
        # CSR sorting boundary. Every other rotated window reuses its values.
        order = np.argsort(_row_keys(ptr,cols), kind="stable")
        cols, values = cols[order], jax.device_put(np.asarray(values)[order], device)
    return ptr, jax.device_put(cols.astype(np.int32),device), values


def face_matrices(geometry, layout, table, plane_ids, edges, budget, retained, *, selection=None,
                  face_pairs=None):
    from .destination_projection import NonAdjacentFaces, project_destinations

    period = operator_period(geometry, layout, table)
    if period > 1 and layout.eta_planes > 2:
        try:
            return project_destinations(geometry, layout, table, plane_ids, edges, budget,
                                        retained, period, selection, face_pairs)
        except (MemoryError, NonAdjacentFaces):
            if selection is not None:
                selection.clear()
    return _merged_face_matrices(geometry, layout, table, plane_ids, edges, budget, retained,
                                 selection=selection)


def _merged_face_matrices(geometry, layout, table, plane_ids, edges, budget, retained, *, selection=None):
    """Coalesce in destination-node order, reusing the proven field-period copies."""
    period = operator_period(geometry, layout, table)
    partial = defaultdict(list)
    period_nodes = period*layout.P
    masses = {}
    partial_bytes = 0
    for plane, ids in enumerate(plane_ids[:period]):
        held = retained + partial_bytes
        if selection is None:
            blocks = _project_plane(geometry, ids, table, budget, held)
        else:
            try:
                blocks = _project_plane(geometry, ids, table, budget, held + selection.nbytes,
                                        selection=selection, plane=plane)
            except MemoryError:
                if not selection.nbytes:
                    raise
                selection.clear()
                blocks = None
            if blocks is None:
                blocks = _project_plane(geometry, ids, table, budget, held)
        for start, stop, c, k, mass in blocks:
            partial_bytes += sum(x.nbytes for x in (*c,k[2],mass))
            plane = start // layout.P
            base = start % period_nodes
            size = stop - start
            # Canonical relative column order is previous, current, next plane.
            rel = (np.asarray(c[1], np.int64) - (plane-1)*layout.P) % layout.nodes
            partial[base,base+size].append(((c[0],rel,c[2]),(k[0],rel,k[2])))
            slot = (base,base+size)
            if slot in masses:
                masses[slot] = masses[slot] + jax.device_put(mass,masses[slot].device)
            else:
                masses[slot] = mass
    out = {int(a): ([],[]) for a in edges[:-1]}
    for start,stop in sorted(partial):
        blocks = partial.pop((start,stop))
        device = next(iter(blocks[0][0][2].devices()))
        if selection is not None and selection.nbytes:
            # Both inputs and power-of-two coalescing scratch are live during
            # the merge. Release optional selections before competing for it.
            entries = sum(len(pair[0][1]) for pair in blocks)
            try:
                budget.require(128*entries, "Neighboring face windows",
                               retained=retained+partial_bytes+selection.nbytes)
            except MemoryError:
                selection.clear()
        merged = []
        for side in range(2):
            ptr, cols, val = _sum_parts([pair[side] for pair in blocks], stop-start, device)
            merged.append((ptr,cols,val))
        for shift in range(0,layout.eta_planes,period):
            plane = start // layout.P + shift
            owner = int(edges[np.searchsorted(edges,plane,side='right')-1])
            offset = (shift-owner)*layout.P
            for windows, csr in zip(out[owner], merged,strict=True):
                windows.append((start+offset,stop+offset,*_rotate_columns(csr,plane,layout)))
    matrices = []
    for a,b in zip(edges[:-1],edges[1:]):
        shape = ((b-a)*layout.P,layout.nodes)
        matrices.append(tuple(RowCSR(shape,sorted(windows,key=lambda item:item[0])) for windows in out[a]))
    base_masses = [masses[slot] for slot in sorted(masses)]
    return matrices, DeviceVector(base_masses*(layout.eta_planes//period))


def _symbolic(columns, keys, table, nodes):
    """Host-side boolean connectivity for one interface; coefficients stay on the mesh."""
    valid = np.arange(table.width) < table.ncol[keys][...,None]
    ptr = np.r_[0,np.cumsum(valid.sum(axis=(1,2)))]
    cols = columns[valid]
    incidence = sparse.csr_matrix((np.ones(len(cols),bool),cols,ptr),shape=(len(keys),nodes))
    pattern = (incidence.T @ incidence).tocsr()
    pattern.sort_indices()
    return incidence,pattern


def _joined(parts, mesh):
    if mesh is None:
        return parts[0]
    shape = (mesh.size*len(parts[0]),*parts[0].shape[1:])
    return jax.make_array_from_single_device_arrays(shape,NamedSharding(mesh,P("work")),parts)


def _pair_values(data, fit):
    # Add the owner-preserving constant and its complementary polynomial
    # coefficients here. Only the existing nine-term fits are routed.
    variable = jnp.concatenate((-fit.sum(axis=-1,keepdims=True),fit),axis=-1)
    pin = jnp.zeros_like(variable[:,:,:1]).at[:,:,0,0].set(1.)
    coef = jnp.concatenate((pin,variable),axis=2)
    moments = data[:,800:].reshape(-1,2,10)
    sign = jnp.array([-1.,1.])
    h = jnp.einsum('gai,gaix->gax',moments,coef)

    def project(gram):
        g = gram.reshape(-1,2,10,2,10)
        return jnp.einsum('gaix,gaibj,gbjy->gaxby',coef,g,coef,optimize='optimal')

    k = project(data[:,:400])*sign[None,:,None,None,None]*sign[None,None,None,:,None]
    c = project(data[:,400:800])*(.5*sign)[None,None,None,:,None]
    return k, c, .5*h


@lru_cache(maxsize=8)
def _assemble_blocks(mesh):
    def kernel(out_k,out_c,out_h,bank,groups,fit,slots,rows):
        k,c,h = _pair_values(bank[groups],fit)
        out_k = out_k.at[slots.ravel()].add(k.ravel(),mode='drop')
        out_c = out_c.at[slots.ravel()].add(c.ravel(),mode='drop')
        out_h = out_h.at[rows.ravel()].add(h.ravel(),mode='drop')
        return out_k,out_c,out_h
    if mesh is not None:
        kernel = jax.shard_map(kernel,mesh=mesh,in_specs=(P('work'),)*8,
                               out_specs=(P('work'),)*3)
    return jax.jit(kernel,donate_argnums=(0,1,2))


def _interface_moments(geometry, ids, table, budget, retained, selection, plane):
    def moments(view, held):
        def project(owners, resident):
            return _make_bank(view, ids, table, budget, resident, owners=owners)
        if selection is not None and view is not geometry:
            return selection.project(plane, view, ids, held, project)
        return project(None, held)
    return with_interface(geometry, ids, budget, retained, moments)


def _project_plane(geometry, ids, table, budget, retained, *, selection=None, plane=None):
    if not len(ids):
        return []
    before = selection.nbytes if selection is not None else 0
    bank,pairs,keys = _interface_moments(geometry,ids,table,budget,retained,selection,plane)
    if selection is not None:
        retained += selection.nbytes - before
    planes = np.unique(pairs//table.P)
    retained += sum(tile.nbytes for tile in bank.tiles)+bank.route.nbytes
    budget.require(len(keys)*table.width*32, "Face support columns",retained=retained)
    columns = _fit_columns(table,keys,pairs,planes)
    retained += columns.nbytes
    nodes = len(planes)*table.P
    incidence,pattern = _symbolic(columns,keys,table,nodes)
    mesh = current_mesh()
    devices = list(mesh.devices.flat) if mesh is not None else jax.local_devices()[:1]
    cuts = np.linspace(0,table.P,len(devices)+1,dtype=np.int64)
    widths = table.ncol[keys].max(axis=1)
    shards = []
    for a,b in zip(cuts[:-1],cuts[1:]):
        # A shard owns the same radial/poloidal rows of both neighboring planes.
        rows = (np.arange(len(planes))[:,None]*table.P+np.arange(a,b)).ravel()
        groups = np.unique(incidence[:,rows].nonzero()[0])
        local = pattern[rows].tocsr()
        shards.append(dict(a=a,b=b,rows=rows,groups=groups,pattern=local))
    nc = _power_capacity(max(s['pattern'].nnz for s in shards))
    nr = _power_capacity(max(len(s['rows']) for s in shards))
    ng = _power_capacity(max(len(s['groups']) for s in shards))
    budget.require(len(devices)*(16*nc+8*nr+820*ng*8), 'Routed pair moments',retained=retained)
    moments = bank.distribute(devices,[s['groups'] for s in shards],ng,budget,retained)
    del bank
    for s in shards:
        # Dense integer slot maps are inexpensive on small slabs and save
        # repeated sparse searches. Bound them together across the interface.
        pattern_s = s['pattern']
        r = np.repeat(np.arange(len(s['rows'])),np.diff(pattern_s.indptr))
        if nodes**2*4 <= min(256<<20,budget.remaining('Face topology')//8,(budget.limit-retained)//8):
            slots = np.full((len(s['rows']),nodes),nc,np.int32)
            slots[r,pattern_s.indices] = np.arange(pattern_s.nnz)
            s['lookup'] = slots
        else:
            s['sparse_keys'] = r.astype(np.int64)*nodes+pattern_s.indices
    out_k = _joined([jnp.zeros(nc,jnp.float64,device=d) for d in devices],mesh)
    out_c = jnp.zeros_like(out_k)
    out_h = _joined([jnp.zeros(nr,jnp.float64,device=d) for d in devices],mesh)
    for width in np.unique(widths):
        scheduled = [np.flatnonzero(widths[s['groups']]==width) for s in shards]
        # Compile by stencil width; a wide physical-wall fit does not inflate
        # every ring pair to that width.
        bytes_per_group = len(devices)*(32*(2*int(width))**2 + 2*10*int(width)*8)
        room = min(budget.remaining("Face row projection"), budget.limit-retained)
        budget.require(bytes_per_group,"Face row projection batch",retained=retained)
        batch = max(1,min(64,min(32<<20,room)//bytes_per_group))
        batch = 1 << (int(batch).bit_length()-1)
        for begin in range(0,max(map(len,scheduled)),batch):
            route,coef,slots,rows = [],[],[],[]
            for device,s,indices in zip(devices,shards,scheduled):
                positions = indices[begin:begin+batch]
                local_index = np.pad(positions,(0,batch-len(positions)))
                group = s['groups'][local_index] if len(s['groups']) else np.zeros(batch,np.int32)
                col = columns[group,:,:width].reshape(batch,-1)
                valid = (np.arange(width)<table.ncol[keys[group]][...,None]).reshape(batch,-1)
                local_r = (col//table.P*(s['b']-s['a']) + col%table.P-s['a'])
                owned = (valid & (col%table.P>=s['a']) & (col%table.P<s['b']) &
                         (np.arange(batch)[:,None]<len(positions)))
                ig, ir = np.nonzero(owned)
                local_slot = np.full((batch,2*width,2*width),nc,np.int32)
                if len(ig):
                    r = local_r[ig,ir,None]
                    if 'lookup' in s:
                        targets = s['lookup'][r,col[ig]]
                    else:
                        targets = np.searchsorted(s['sparse_keys'],r*nodes+col[ig])
                    local_slot[ig,ir] = np.where(valid[ig],targets,nc)
                route.append(jax.device_put(local_index.astype(np.int32),device))
                coef.append(jax.device_put(table.C[keys[group],:,:width-1],device))
                slots.append(jax.device_put(local_slot,device))
                rows.append(jax.device_put(np.where(owned,local_r,nr).astype(np.int32),device))
            out_k,out_c,out_h = _assemble_blocks(mesh)(out_k,out_c,out_h,moments,
                                                       *(_joined(v,mesh) for v in (route,coef,slots,rows)))
    result = []
    global_cols = (planes[:,None]*table.P+np.arange(table.P)).ravel().astype(np.int32)
    outputs = {s.device:(s.data,c.data,h.data) for s,c,h in
               zip(out_k.addressable_shards,out_c.addressable_shards,out_h.addressable_shards)}
    for device,s in zip(devices,shards):
        k,c,h = outputs[device]
        size = s['b']-s['a']
        if not size:
            continue
        local = s['pattern']
        for i,p in enumerate(planes):
            sl = slice(i*size,(i+1)*size)
            ptr = local.indptr[sl.start:sl.stop+1]
            first,last = int(ptr[0]),int(ptr[-1])
            pointer = jax.device_put(ptr-first,device)
            indices = jax.device_put(global_cols[local.indices[first:last]],device)
            start = p*table.P+s['a']
            cv, kv, hv = (jax.device_put(np.asarray(x)[span].copy(), device)
                          for x, span in ((c, slice(first,last)), (k, slice(first,last)), (h,sl)))
            result.append((start,start+size,(pointer,indices,cv),(pointer,indices,kv),hv))
    return sorted(result,key=lambda r:r[0])
