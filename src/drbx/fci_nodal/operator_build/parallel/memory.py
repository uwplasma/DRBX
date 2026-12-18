"""Build canonical parallel operators with one shared numerical mesh."""
import jax
import jax.numpy as jnp
import numpy as np

from ...build_mesh import current_mesh, local_prefix
from ...geometry_build.face_bank import with_interface
from ...case.budget import BuildBudget
from ...operators.parallel.geometry_io import Layout
from ...operators.parallel.weights import POWERS
from .face_projection import face_matrices, operator_period, take_columns
from .jump_records import select
from .mass import wall_area, wall_factor
from .row_csr import RowCSR
from .selected_faces import COLUMNS, SelectedFaces, capture
from .weights import build_fit_table, evaluate_rows
from .vectors import DeviceVector, local_chunks


def _routes(geometry, layout, rows=32000, *, with_pairs=False):
    used = np.zeros(layout.period_nodes, bool)
    wall_used = np.zeros_like(used)
    wall_planes = np.empty(geometry.shape('wall')[0],np.int32)
    def owners(name,columns):
        if hasattr(geometry,"owner_windows"):
            yield from geometry.owner_windows(name,rows)
            return
        ranges = (geometry.source_face_ranges(rows) if name=="faces" and hasattr(geometry,"source_face_ranges")
                  else geometry.ranges(name,rows))
        for lo,hi in ranges:
            values = take_columns(geometry,name,np.arange(lo,hi),columns)
            yield lo,np.asarray(values,np.int64)[:hi-lo]

    for lo,values in owners("wall",(0,)):
        ids = values[:,0]
        wall_used[ids % layout.period_nodes] = True
        wall_planes[lo:lo+len(ids)] = ids // layout.P
    by_plane = [[] for _ in range(layout.eta_planes)]
    pairs = [[] for _ in by_plane]
    period = getattr(geometry,"face_period_planes",layout.eta_planes)
    for lo,own in owners("faces",(0,1)):
        used[own % layout.period_nodes] = True
        launch = own[:,0] // layout.P
        for plane in np.unique(launch):
            local = np.flatnonzero(launch == plane)
            by_plane[plane].append(lo + local)
            if with_pairs:
                left, right = own[local].T
                pairs[plane].append(np.unique(left * np.int64(layout.nodes) + right))
    routed = [np.concatenate(ids) if ids else np.empty(0,np.int64) for ids in by_plane]
    for ids in routed:
        if np.any(ids[1:]<ids[:-1]):
            ids.sort()
    if period < layout.eta_planes and hasattr(geometry, "source_face_ranges"):
        for plane in range(period, layout.eta_planes):
            routed[plane] = geometry.period_face_ids(routed[plane%period], plane//period)
        # Independent parallel fit periods can span several geometry periods.
        shifted = used.copy()
        for shift in range(period, layout.eta_planes, period):
            used |= np.roll(shifted,shift*layout.P)
    result = np.flatnonzero(used | wall_used),np.flatnonzero(wall_used),routed,wall_planes
    if not with_pairs:
        return result
    pairs = [np.column_stack(divmod(np.unique(np.concatenate(parts)), layout.nodes))
             if parts else np.empty((0, 2), np.int64) for parts in pairs]
    if period < layout.eta_planes and hasattr(geometry, "source_face_ranges"):
        for plane in range(period, layout.eta_planes):
            translated = (pairs[plane % period] + (plane - plane % period) * layout.P) % layout.nodes
            pairs[plane] = translated[np.lexsort((translated[:, 1], translated[:, 0]))]
    return (*result, pairs)


def _routing_keys(geometry, ids, eta_planes):
    values = np.asarray(take_columns(geometry, "faces", ids, (0,1,4)))[:len(ids)]
    interface = np.rint(values[:,2]*eta_planes/(2*np.pi)).astype(np.int64) % eta_planes
    keys = np.column_stack((values[:,:2].astype(np.int64), interface))
    provenance = np.asarray(geometry.take("face_splice_provenance",ids))
    return np.column_stack((keys,provenance))


def _pair_batches(geometry, layout, ids, budget, retained):
    """Keep each numerical pair intact even when a whole plane cannot fit."""
    available = min(budget.remaining("Face quadrature"), budget.limit - retained)
    if len(ids) * 768 <= available:
        yield ids
        return
    # Route on the four integer group keys before materializing expensive face rows.
    # The last sort component within a group is its canonical source ordinal.
    routing = len(ids) * 112
    budget.require(routing + 768, "Face pair routing", retained=retained)
    keys = np.empty((len(ids), 4), dtype=np.int64)
    tile = max(1, min(32000, (available - routing) // 768))
    for first in range(0, len(ids), tile):
        sl = slice(first, first + tile)
        idx = ids[sl]
        keys[sl] = _routing_keys(geometry, idx, layout.eta_planes)
    order = np.lexsort((ids, *keys.T[::-1]))
    ordered = keys[order]
    boundaries = np.r_[0, np.flatnonzero(np.any(ordered[1:] != ordered[:-1], axis=1)) + 1, len(ids)]
    del keys, ordered
    route_bytes = order.nbytes + boundaries.nbytes
    group = 0
    while group < len(boundaries) - 1:
        available = min(budget.remaining("Face quadrature"), budget.limit - retained - route_bytes)
        first = int(boundaries[group])
        last_group = np.searchsorted(boundaries, first + available // 768, side="right") - 1
        if last_group <= group:
            needed = 768 * int(boundaries[group + 1] - first)
            raise MemoryError(f"One face pair requires approximately {needed} bytes, available {available}")
        yield ids[order[first:boundaries[last_group]]]
        group = last_group


def _select_plane(view, layout, face_ids, plane, budget, held, retain_columns, route=None):
    plane_ids, plane_mu = [], []
    batches = ((face_ids, route),) if route is not None else (
        (ids, _routing_keys(view, ids, layout.eta_planes))
        for ids in _pair_batches(view, layout, face_ids, budget, held))
    mesh = current_mesh()
    device = mesh.devices.flat[plane % mesh.size] if mesh is not None else jax.local_devices()[0]
    for ids, keys in batches:
        def gather(at):
            return take_columns(view, "faces", ids[at], (2, 3, 10))
        room = min(budget.remaining("Face pair cubature"), budget.limit - held)
        chosen, mu, _ = select(None, keys, ids, 2, output_device=device, gather=gather,
                               batch_rows=max(1, room // 512))
        plane_ids.append(chosen)
        plane_mu.append(mu)
        held += chosen.nbytes + mu.nbytes
    chosen = np.concatenate(plane_ids)
    rows = capture(view, chosen) if retain_columns else None
    return chosen, DeviceVector(plane_mu), rows


class _InterfaceSelections:
    """Retain selected outputs from the shared interface pass within the build budget."""

    def __init__(self, layout, budget):
        self.layout = layout
        self.budget = budget
        self.planes = {}
        self.nbytes = 0

    @staticmethod
    def _bytes(payload):
        return sum(array.nbytes for array in payload if array is not None)

    def clear(self):
        self.planes.clear()
        self.nbytes = 0

    def discard(self, first, stop):
        for plane in range(first, stop):
            payload = self.planes.pop(plane, None)
            if payload is not None:
                self.nbytes -= self._bytes(payload)

    def project(self, plane, view, ids, held, project):
        """Use the same packed rows and owner keys for matrix and record grouping."""
        try:
            matrix, payload = self._prepare(plane, view, ids, held, project)
        except MemoryError:
            pass
        else:
            self.planes[plane] = payload
            self.nbytes += self._bytes(payload)
            return matrix
        # Keeping the two stages independent allows tighter working sets.
        return project(None, held)

    def _prepare(self, plane, view, ids, held, project):
        self.budget.require(len(ids) * (768 + 64), "Shared face interface", retained=held)
        route = _routing_keys(view, ids, self.layout.eta_planes)
        with view.reserve(route.nbytes):
            payload = _select_plane(view, self.layout, ids, plane, self.budget,
                                    held + route.nbytes, True, route=route)
            selected_bytes = self._bytes(payload)
            with view.reserve(selected_bytes):
                matrix = project(route[:, :2], held + route.nbytes + selected_bytes)
        return matrix, payload


@jax.jit
def _pack_stencil(data, cols, valid, keep_zeros):
    sort_key = jnp.where(valid,cols,jnp.iinfo(jnp.int32).max)
    order = jnp.argsort(sort_key,axis=1,stable=True)
    cols,data,valid = (jnp.take_along_axis(x,order,axis=1) for x in (cols,data,valid))
    keep = valid & (keep_zeros | (data != 0))
    ptr = jnp.r_[jnp.int32(0),jnp.cumsum(keep.sum(axis=1),dtype=jnp.int32)]
    positions = jnp.nonzero(keep.ravel(),size=data.size,fill_value=0)[0]
    return ptr,cols.ravel()[positions],data.ravel()[positions]


def _stencil_windows(prepared, owners, start, keep_zeros, owner_chunks=None):
    """Sort and pack on each producing device before passing its window to the writer."""
    values, cols, valid = prepared
    for shard in sorted(values.addressable_shards,key=lambda s:s.index[0].start or 0):
        at = shard.index[0]
        first = at.start or 0
        stop = min(at.stop or len(owners),len(owners))
        if stop <= first or shard.replica_id:
            continue
        # Mask tail rows before compaction so both the sort and scan reuse
        # the capacity of the stencil evaluator, independent of the live nnz.
        live = stop - first
        data = shard.data
        local_cols = np.zeros(data.shape, np.int32)
        mask = np.zeros(data.shape, bool)
        local_cols[:live] = cols[first:stop]
        mask[:live] = valid[first:stop]
        ptr, ordered_cols, weights = _pack_stencil(data, jax.device_put(local_cols, shard.device),
                                                   jax.device_put(mask, shard.device), keep_zeros)
        nnz = int(np.asarray(ptr)[live])
        if owner_chunks is not None:
            owner_chunks.append(jax.device_put(owners[first:stop].astype(np.int32),shard.device))
        yield (start+first, start+stop, local_prefix(ptr, live+1),
               local_prefix(ordered_cols, nnz), local_prefix(weights, nnz))


def _records(geometry, layout, table, by_plane, first_plane, cache, budget, retained, face_chunk, *, selection=None):
    args = geometry, layout, table, by_plane, first_plane
    # Publish periodic selections only after the owner's records finish. An
    # owner can cross a source-period seam before exhausting its memory.
    trial_cache = cache.copy()
    if getattr(geometry, "mesh", None) is not None and hasattr(geometry, "interface_blocks"):
        try:
            records = _build_records(*args, trial_cache, budget, retained, face_chunk,
                                     columns=SelectedFaces(), selection=selection)
        except MemoryError:
            trial_cache = cache.copy()
        else:
            cache.update(trial_cache)
            return records
    records = _build_records(*args, trial_cache, budget, retained, face_chunk,
                             columns=None, selection=selection)
    cache.update(trial_cache)
    return records


def _build_records(geometry, layout, table, by_plane, first_plane, cache, budget, retained, face_chunk, columns,
                   selection=None):
    selected, weights = [], []
    kept = 0
    period = operator_period(geometry,layout,table)
    for p,plane in enumerate(by_plane,first_plane):
        source = p % period
        held = retained + kept + (columns.nbytes if columns is not None else 0)
        if p < period:
            prepared = selection.planes.get(p) if selection is not None else None
            if prepared is None:
                def select_rows(view, resident):
                    return _select_plane(view, layout, plane, p, budget, resident, columns is not None)
                chosen, mu, rows = with_interface(geometry, plane, budget, held, select_rows)
            else:
                chosen, mu, rows = prepared
            if period < layout.eta_planes:
                cache[p] = (chosen, mu)
        else:
            originals, mu = cache[source]
            chosen = geometry.period_face_ids(originals, p//period)
            rows = None
            if columns is not None and source not in columns.sources and len(chosen):
                # This owner's first image can belong to a different owner's source period.
                rows = with_interface(geometry, plane, budget, held, lambda view, _: capture(view, chosen))
        if columns is not None and len(chosen):
            if rows is None and source not in columns.sources:
                columns = None
            else:
                columns.append(source, p, len(chosen), rows)
        del rows
        kept += chosen.nbytes + mu.nbytes
        selected.append(chosen)
        weights.append(mu)
    column_bytes = columns.nbytes if columns is not None else 0
    budget.require(3*kept + column_bytes, 'Ordered quadrature rows',retained=retained+kept)
    selected = np.concatenate(selected)
    weights = DeviceVector(chunk for group in weights for chunk in group.chunks)
    order = np.argsort(selected)
    selected, weights = selected[order],weights.permute(order,face_chunk)
    if columns is not None and len(selected):
        columns.order(order, layout, budget, retained+kept)
        kept += columns.nbytes
    ell = []
    sides = ([],[])
    owner_chunks = ([],[])
    per_row = 2*table.width*12 + 16
    budget.require(len(selected)*per_row, 'Face interpolation stencils',retained=retained+kept)
    room = min(budget.limit-retained-kept-len(selected)*per_row,budget.remaining('Face interpolation'))
    budget.require(table.width*256, "One face interpolant",retained=retained+kept+len(selected)*per_row)
    chunk = max(1,min(face_chunk,room//(table.width*256)))
    for first in range(0,len(selected),chunk):
        sl = slice(first,first+chunk)
        at = selected[sl]
        if columns is None:
            f = take_columns(geometry, 'faces', at, COLUMNS)
        else:
            f = columns.read(sl, budget, retained+kept+len(selected)*per_row)
        ell.extend(local_chunks(f[:,6],len(at)))
        rows = np.asarray(f)[:len(at)]
        for side in range(2):
            col = 2+2*side
            owners = rows[:,side]
            prepared = evaluate_rows(table,owners,rows[:,col:col+2])
            sides[side].extend(_stencil_windows(prepared,owners,first,True,owner_chunks[side]))
    shape = (len(selected),layout.nodes)
    index,columns,lengths = table.index,table.ids,table.ncol
    period_nodes,plane_nodes = layout.period_nodes,table.P
    def support(owner):
        key = index[owner % period_nodes]
        return np.sort(columns[key,:lengths[key]].astype(np.int32) + owner//plane_nodes*plane_nodes)
    left,right = (RowCSR(shape,windows) for windows in sides)
    for matrix,chunks in zip((left,right),owner_chunks,strict=True):
        matrix.stencil_owner_chunks = tuple(chunks)
        matrix.stencil_supports = support
    return dict(face_ids=selected,mu=weights,ell=DeviceVector(ell),L=left,R=right)


def _walls(geometry, table, layout, evaluator, a, b, planes, h0, budget, retained):
    ids = np.flatnonzero((planes>=a)&(planes<b))
    h,blocks,windows = [],[],[]
    # Keep the final merged geometry in the same order as the wall trace rows.
    geometry_bytes = len(ids) * (3 * 8 + 4)
    budget.require(geometry_bytes, "Wall hit geometry", retained=retained)
    retained += geometry_bytes
    endpoint_hits = np.empty((len(ids),3))
    launch_nodes = np.empty(len(ids), np.int32)
    fields = {name:[] for name in ("flux","leg","area_ratio")}
    per_row = 224*table.width + 4096
    budget.require(per_row, "One wall observation", retained=retained)
    room = min(budget.remaining("Wall observations"),budget.limit-retained)
    chunk = max(1,min(2048,room//per_row))
    # Packing drops zeros and sorts columns. The factor needs the original
    # dense values in fit-table order, so retain them only when they fit.
    cache_bytes = len(ids) * table.width * np.dtype(np.float64).itemsize
    cubic = (np.empty((len(ids), table.width), np.float64)
             if cache_bytes and cache_bytes + chunk*per_row <= room else None)
    for start in range(0,len(ids),chunk):
        at = ids[start:start+chunk]
        f = take_columns(geometry,'wall',at,tuple(range(10)))
        geometry_rows = np.asarray(f)[:len(at)]
        owners = geometry_rows[:,0]
        launch_nodes[start:start+len(at)] = geometry_rows[:, 0]
        endpoint_hits[start:start+len(at)] = geometry_rows[:, 1:4]
        prepared = evaluate_rows(table,owners,geometry_rows[:,4:6])
        windows.extend(_stencil_windows(prepared,owners,start,False))
        if cubic is not None:
            cubic[start:start+len(at)] = np.asarray(prepared[0])[:len(at)]
        area = wall_area(evaluator,layout,f)
        fields["flux"].extend(local_chunks(f[:,6],len(at)))
        fields["leg"].extend(local_chunks(f[:,7]*f[:,8],len(at)))
        fields["area_ratio"].extend(local_chunks(area,len(at)))
    ratio = DeviceVector(fields["area_ratio"])
    # Physical wall blocks are complete within each launch plane. Preserve
    # original hit IDs as the eventual on-disk observation order.
    grams = {}
    mesh = current_mesh()
    devices = mesh.devices.flat if mesh is not None else jax.local_devices()[:1]

    def factor(p, ind, cubic, retained):
        values_bytes = len(ind) * table.width * np.dtype(np.float64).itemsize if cubic is not None else 0
        held = retained if cubic is None else retained + cubic.nbytes
        budget.require(len(ind)*160 + values_bytes, "Wall plane routing",retained=held)
        f = take_columns(geometry,'wall',ind,tuple(range(10)))
        positions = np.searchsorted(ids,ind)
        area = ratio.take(positions,devices[p%len(devices)])
        values = cubic[positions] if cubic is not None else None
        return wall_factor(table,layout,p,f,area,h0[p*layout.P:(p+1)*layout.P],
                           budget,held+values_bytes,count=len(ind),values=values)

    for p in range(a,b):
        ind = np.flatnonzero(planes==p)
        if cubic is not None:
            try:
                m, block, gram = factor(p, ind, cubic, retained)
            except MemoryError:
                cubic = None
        if cubic is None:
            m, block, gram = factor(p, ind, None, retained)
        h.append(m)
        if block is not None:
            active,lu,piv = block
            grams[p] = gram
            blocks.append((active+(p-a)*layout.P,lu,piv))
            retained += active.nbytes+lu.nbytes+piv.nbytes
    return dict(H=DeviceVector(h), wall_ids=ids, blocks=blocks, wall_fields=fields,
                endpoint_hits=endpoint_hits, launch_nodes=launch_nodes,
                Rwall=RowCSR((len(ids),layout.nodes),windows),dirichlet_grams=grams)


def build_parallel(options, geometry, evaluator, edges, *, memory_budget_bytes):
    layout = Layout.from_options(options)
    budget = BuildBudget(memory_budget_bytes)
    faces, wall = geometry.shape('faces')[0], geometry.shape('wall')[0]
    routing_bytes = 16*faces + 24*wall + layout.period_nodes*24
    per_row = 128 if hasattr(geometry,"owner_windows") else 480
    budget.require(routing_bytes+per_row,"Face routing")
    available = budget.remaining("Face routing")-routing_bytes
    with_pairs = 8*faces + per_row <= available
    available -= 8*faces if with_pairs else 0
    row_limit = max(1,min(options.shard_rows,available//per_row))
    used, wall_keys, routed, planes, *pair_routes = _routes(
        geometry, layout, row_limit, with_pairs=with_pairs)
    face_pairs = pair_routes[0] if pair_routes else None
    del pair_routes
    retained = sum(ix.nbytes for ix in routed)+used.nbytes+wall_keys.nbytes+planes.nbytes
    width = min(layout.P,max((*options.support_widths,*options.expand_widths)))
    fits = min(len(used),2*layout.P)
    budget.require(fits*(8*width*(3*len(POWERS)+2)+1536)+8*layout.period_nodes,
                   'Cubic fit table',retained=retained)
    table = build_fit_table(layout,used,wall_keys,options)
    retained += sum(v.nbytes for v in vars(table).values() if isinstance(v,np.ndarray))
    selection = _InterfaceSelections(layout, budget)
    pair_bytes = sum(pairs.nbytes for pairs in face_pairs) if face_pairs is not None else 0
    matrices,h0 = face_matrices(geometry,layout,table,routed,edges,budget,retained+pair_bytes,
                               selection=selection,face_pairs=face_pairs)
    del face_pairs
    retained += h0.nbytes + sum(m.nbytes for pair in matrices for m in pair)
    owners,selection_cache = [],{}
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        try:
            out = _records(geometry, layout, table, routed[a:b], a, selection_cache, budget,
                           retained + selection.nbytes, options.face_chunk, selection=selection)
        except MemoryError:
            if not selection.nbytes:
                raise
            selection.clear()
            out = None
        if out is None:
            out = _records(geometry, layout, table, routed[a:b], a, selection_cache, budget,
                           retained, options.face_chunk)
        selection.discard(a, b)
        retained += sum(v.nbytes for v in out.values())
        try:
            wall = _walls(geometry, table, layout, evaluator, a, b, planes, h0, budget,
                          retained + selection.nbytes)
        except MemoryError:
            if not selection.nbytes:
                raise
            selection.clear()
            wall = None
        if wall is None:
            wall = _walls(geometry, table, layout, evaluator, a, b, planes, h0, budget, retained)
        retained += sum(v.nbytes for v in wall.values() if hasattr(v,'nbytes'))
        out.update(wall,C=matrices[i][0],K_N=matrices[i][1])
        owners.append(out)
    if len(owners)==1:
        owners[0]['record_ids'] = range(len(owners[0]['face_ids']))
    else:
        budget.require(sum(len(out['face_ids']) for out in owners)*24,
                       'Parallel row ordinals',retained=retained)
        all_ids = np.sort(np.concatenate([out['face_ids'] for out in owners]))
        for out in owners:
            out['record_ids'] = np.searchsorted(all_ids,out['face_ids'])
    return owners
