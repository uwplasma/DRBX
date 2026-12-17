"""Project each interface once into the final rows on its neighboring planes."""
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P
from scipy import sparse

from ...build_mesh import current_mesh, local_prefix
from .face_projection import (_interface_moments, _joined, _pair_values, _power_capacity,
                              _rotate_columns, _symbolic, take_columns)
from .row_csr import RowCSR
from .vectors import DeviceVector


class NonAdjacentFaces(ValueError):
    """A geometry reader supplied faces outside the two-plane interface."""


@dataclass
class _Interface:
    pairs: np.ndarray
    keys: np.ndarray
    columns: np.ndarray
    pattern: sparse.csr_matrix
    groups: tuple


def _interface(geometry, ids, plane, table, layout, cuts, pairs, budget, retained):
    if pairs is None:
        budget.require(48 * len(ids), "Face pair topology", retained=retained)
        owners = np.asarray(take_columns(geometry, "faces", ids, (0, 1)), np.int64)[:len(ids)]
        pairs = np.unique(owners, axis=0)
    if (np.any(pairs[:, 0] // layout.P != plane)
            or np.any(pairs[:, 1] // layout.P != (plane + 1) % layout.eta_planes)):
        raise NonAdjacentFaces(plane)
    keys = table.index[pairs % layout.period_nodes]
    if np.any(keys < 0):
        raise ValueError("Missing owner pair fit")
    budget.require(len(keys) * table.width * 32, "Face support columns", retained=retained)
    columns = table.ids[keys] + np.arange(2)[None, :, None] * layout.P
    columns = np.where(np.arange(table.width) < table.ncol[keys][..., None],
                       columns, 0).astype(np.int32)
    incidence, pattern = _symbolic(columns, keys, table, 2 * layout.P)
    groups = tuple(np.unique(incidence[:, np.r_[np.arange(a, b),
                                               layout.P + np.arange(a, b)]].nonzero()[0])
                   for a, b in zip(cuts[:-1], cuts[1:], strict=True))
    return _Interface(pairs, keys, columns, pattern, groups)


@dataclass
class _Destination:
    plane: int
    patterns: list
    values: tuple
    capacity: int
    rows: int

    @property
    def nbytes(self):
        return (sum(x.nbytes for x in self.values)
                + sum(p.indptr.nbytes + p.indices.nbytes + p.data.nbytes for p in self.patterns))


def _destination(plane, left, right, nodes, cuts, mesh, devices, budget, retained):
    # Cross-plane entries come from one interface each. The two same-plane
    # graphs can overlap, so union their slots before projecting either one.
    previous = left.pattern[nodes:]
    following = right.pattern[:nodes]
    pattern = sparse.hstack((previous[:, :nodes],
                             previous[:, nodes:].maximum(following[:, :nodes]),
                             following[:, nodes:]), format="csr")
    pattern.sort_indices()
    patterns = [pattern[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    nc = _power_capacity(max(p.nnz for p in patterns))
    nr = _power_capacity(max(np.diff(cuts)))
    budget.require(len(devices) * (16 * nc + 8 * nr) + 2 * (pattern.nnz * 5 + pattern.indptr.nbytes),
                   "Destination face rows", retained=retained)
    k = _joined([jnp.zeros(nc, jnp.float64, device=d) for d in devices], mesh)
    h = _joined([jnp.zeros(nr, jnp.float64, device=d) for d in devices], mesh)
    return _Destination(plane, patterns, (k, jnp.zeros_like(k), h), nc, nr)


def _slot_lookup(pattern, shift, nodes, capacity, dense):
    """Map the current interface's two planes to this destination's slots."""
    rows = np.repeat(np.arange(pattern.shape[0]), np.diff(pattern.indptr))
    cols = pattern.indices - shift
    keep = (cols >= 0) & (cols < nodes)
    indices = np.flatnonzero(keep).astype(np.int32)
    if dense:
        lookup = np.full((pattern.shape[0], nodes), capacity, np.int32)
        lookup[rows[keep], cols[keep]] = indices
        return lookup
    return rows[keep] * nodes + cols[keep], indices


@lru_cache(maxsize=8)
def _accumulate(mesh):
    def kernel(lk, lc, lh, rk, rc, rh, bank, groups, fit, left_slots, right_slots,
               left_rows, right_rows):
        k, c, h = _pair_values(bank[groups], fit)

        def add(side, out_k, out_c, out_h, slots, rows):
            return (out_k.at[slots.ravel()].add(k[:, side].ravel(), mode="drop"),
                    out_c.at[slots.ravel()].add(c[:, side].ravel(), mode="drop"),
                    out_h.at[rows.ravel()].add(h[:, side].ravel(), mode="drop"))

        return (*add(0, lk, lc, lh, left_slots, left_rows),
                *add(1, rk, rc, rh, right_slots, right_rows))

    if mesh is not None:
        kernel = jax.shard_map(kernel, mesh=mesh, in_specs=(P("work"),) * 13,
                               out_specs=(P("work"),) * 6)
    return jax.jit(kernel, donate_argnums=tuple(range(6)))


def _row_slots(columns, valid, radial, owned, lookup, capacity, nodes):
    batch, _, width = columns.shape
    group, row = np.nonzero(owned)
    slots = np.full((batch, width, 2 * width), capacity, np.int32)
    if len(group):
        packed = columns[group].reshape(-1, 2 * width)
        local = radial[group, row, None]
        mask = valid[group].reshape(-1, 2 * width)
        if isinstance(lookup, np.ndarray):
            target = lookup[local, packed]
        else:
            keys, offsets = lookup
            if not len(keys):
                return slots
            positions = np.searchsorted(keys, local * nodes + packed)
            target = offsets[np.minimum(positions, len(keys) - 1)]
        slots[group, row] = np.where(mask, target, capacity)
    return slots


def _project(plan, bank, destinations, table, cuts, mesh, devices, budget, retained):
    left, right = destinations
    ng = _power_capacity(max(map(len, plan.groups)))
    bank_bytes = sum(tile.nbytes for tile in bank.tiles) + bank.route.nbytes
    moments_bytes = len(devices) * 820 * ng * 8
    budget.require(moments_bytes, "Routed pair moments", retained=retained + bank_bytes)
    moments = bank.distribute(devices, plan.groups, ng, budget, retained + bank_bytes)
    retained += moments_bytes
    nodes = 2 * table.P
    room = min(budget.remaining("Face destination lookup"), budget.limit - retained)
    dense_bytes = 4 * nodes**2
    dense = dense_bytes <= min(256 << 20, room // 8)
    lookup_bytes = dense_bytes if dense else 12 * sum(p.nnz for d in destinations for p in d.patterns)
    budget.require(lookup_bytes, "Face destination lookup", retained=retained)
    retained += lookup_bytes
    lookups = [tuple(_slot_lookup(p, shift, nodes, d.capacity, dense) for p in d.patterns)
               for d, shift in ((left, table.P), (right, 0))]
    widths = table.ncol[plan.keys].max(axis=1)
    values = (*left.values, *right.values)
    for width in np.unique(widths):
        scheduled = [np.flatnonzero(widths[group] == width) for group in plan.groups]
        per_group = len(devices) * (32 * (2 * int(width))**2 + 2 * 10 * int(width) * 8)
        room = min(budget.remaining("Face row projection"), budget.limit - retained)
        budget.require(per_group, "Face row projection batch", retained=retained)
        batch = 1 << (max(1, min(64, min(32 << 20, room) // per_group)).bit_length() - 1)
        for begin in range(0, max(map(len, scheduled)), batch):
            parts = [[] for _ in range(6)]
            for i, (device, groups, todo) in enumerate(zip(devices, plan.groups, scheduled, strict=True)):
                active = todo[begin:begin + batch]
                positions = np.pad(active, (0, batch - len(active)))
                group = groups[positions] if len(groups) else np.zeros(batch, np.int32)
                keys = plan.keys[group]
                columns = plan.columns[group, :, :width]
                valid = np.arange(width) < table.ncol[keys][..., None]
                radial = columns % table.P - cuts[i]
                owned = (valid & (radial >= 0) & (radial < cuts[i + 1] - cuts[i])
                         & (np.arange(batch)[:, None, None] < len(active)))
                payload = [positions.astype(np.int32), table.C[keys, :, :width - 1]]
                payload.extend(_row_slots(columns, valid, radial[:, side], owned[:, side],
                                          lookups[side][i], dest.capacity, nodes)
                               for side, dest in enumerate(destinations))
                payload.extend(np.where(owned[:, side], radial[:, side], dest.rows).astype(np.int32)
                               for side, dest in enumerate(destinations))
                for part, data in zip(parts, payload, strict=True):
                    part.append(jax.device_put(data, device))
            values = _accumulate(mesh)(*values, moments, *(_joined(p, mesh) for p in parts))
    left.values, right.values = values[:3], values[3:]


@jax.jit
def _compact(ptr, cols, values):
    keep = values != 0
    counts = jnp.r_[jnp.int32(0), jnp.cumsum(keep, dtype=jnp.int32)]
    indices = jnp.nonzero(keep, size=len(values), fill_value=0)[0]
    return counts[ptr], cols[indices], values[indices], counts[-1]


def _compact_window(ptr, cols, data, rows):
    pointer, indices, values, count = _compact(ptr, cols, data)
    stop = int(count)
    return local_prefix(pointer, rows+1), local_prefix(indices, stop), local_prefix(values, stop)


def _publish(dest, layout, period, cuts, edges, out):
    k, c, h = dest.values
    mass = []
    stored = 0
    size = layout.P
    for i, (ks, cs, hs) in enumerate(zip(k.addressable_shards, c.addressable_shards,
                                         h.addressable_shards, strict=True)):
        a, b = cuts[i:i + 2]
        if a == b:
            continue
        pattern = dest.patterns[i]
        ptr = jax.device_put(np.pad(pattern.indptr, (0, dest.rows - (b - a)), mode="edge"), ks.device)
        padding = (0, dest.capacity - pattern.nnz)
        regular = None
        mass.append(local_prefix(hs.data, b-a))
        for plane in range(dest.plane, layout.eta_planes, period):
            if plane in (0, layout.eta_planes - 1):
                # Only the two wrap planes change the block order. The known
                # structural permutation is shared by both numerical masks.
                absolute = (pattern.indices + (plane - 1) * size) % layout.nodes
                rows = np.repeat(np.arange(b-a, dtype=np.int64), np.diff(pattern.indptr))
                order = np.argsort(rows * layout.nodes + absolute, kind="stable")
                cols = jax.device_put(np.pad(absolute[order], padding), ks.device)
                permutation = jax.device_put(np.r_[order, np.arange(pattern.nnz, dest.capacity)]
                                             .astype(np.int32), ks.device)
                compacted = [_compact_window(ptr, cols, data[permutation], b-a)
                             for data in (cs.data, ks.data)]
            else:
                if regular is None:
                    cols = jax.device_put(np.pad(pattern.indices, padding), ks.device)
                    regular = [_compact_window(ptr, cols, data, b-a) for data in (cs.data, ks.data)]
                compacted = [_rotate_columns(csr, plane, layout) for csr in regular]
            owner = int(np.searchsorted(edges, plane, side="right") - 1)
            offset = (plane - edges[owner]) * size
            for windows, csr in zip(out[owner], compacted, strict=True):
                windows.append((offset + a, offset + b, *csr))
                stored += sum(x.nbytes for x in csr)
    return mass, stored + sum(x.nbytes for x in mass)


def project_destinations(geometry, layout, table, routed, edges, budget, retained, period,
                         selection, face_pairs):
    mesh = current_mesh()
    devices = list(mesh.devices.flat) if mesh is not None else jax.local_devices()[:1]
    cuts = np.linspace(0, layout.P, len(devices) + 1, dtype=np.int64)
    out = [([], []) for _ in edges[:-1]]
    masses = [None] * period
    published = 0

    def held():
        return retained + published + (selection.nbytes if selection is not None else 0)

    @lru_cache(maxsize=3)
    def interface(plane):
        pairs = face_pairs[plane] if face_pairs is not None else None
        return _interface(geometry, routed[plane], plane, table, layout, cuts, pairs, budget, held())

    previous = interface(period - 1)
    source = interface(0)
    seam = _destination(0, previous, source, layout.P, cuts, mesh, devices, budget, held())
    del previous
    left = seam
    for plane in range(period):
        last = plane == period - 1
        if last:
            right = seam
        else:
            following = interface(plane + 1)
            active = seam.nbytes + (left.nbytes if left is not seam else 0)
            right = _destination(plane + 1, source, following, layout.P, cuts, mesh, devices, budget,
                                 held() + active)
        active = left.nbytes + right.nbytes + (seam.nbytes if seam is not left and seam is not right else 0)
        if len(routed[plane]):
            bank, pairs, keys = _interface_moments(geometry, routed[plane], table, budget, held() + active,
                                                  selection, plane)
            if not np.array_equal(pairs, source.pairs) or not np.array_equal(keys, source.keys):
                raise ValueError("Inconsistent face pair projection topology")
            _project(source, bank, (left, right), table, cuts, mesh, devices, budget, held() + active)
            del bank
        for done in ((left, seam) if last else (() if left is seam else (left,))):
            # Published CSR arrays and mass remain resident until case layout.
            budget.require(48 * done.capacity, "Compact destination face rows", retained=held() + active)
            masses[done.plane], stored = _publish(done, layout, period, cuts, edges, out)
            published += stored
        left = right
        if not last:
            source = following
    matrices = [tuple(RowCSR(((b - a) * layout.P, layout.nodes), sorted(windows, key=lambda w: w[0]))
                      for windows in owner)
                for a, b, owner in zip(edges[:-1], edges[1:], out, strict=True)]
    chunks = [chunk for plane in masses for chunk in plane]
    return matrices, DeviceVector(chunks * (layout.eta_planes // period))
