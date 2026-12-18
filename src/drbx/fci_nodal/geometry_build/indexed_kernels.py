"""Sharded bulk-face observations, convex tile intersections and quadrature."""

from functools import cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from .compiled_fieldline_tracer import _make
from .compiled_polygons import clip_polygon, cross
from .tile_candidates import TileCandidates


def _size(required):
    """Bucket dynamic counts so the same programs serve successive planes."""
    return 1 << (max(1, int(required)) - 1).bit_length()


def _batch(function, mesh):
    # Each mesh device owns its contiguous source triangles, including the
    # vertex and edge halo they reference. Only diagnostics cross devices.
    spec = P(mesh.axis_names[0])
    return jax.jit(jax.shard_map(jax.vmap(function), mesh=mesh, in_specs=spec,
                                 out_specs=spec, check_vma=False))


def _maxima(array):
    return np.max(np.asarray(array), axis=0)


def _packed(mask, size):
    indices = jnp.nonzero(mask.ravel(), size=size, fill_value=0)[0]
    return indices, jnp.arange(size) < mask.sum()


def _partition(triangles):
    vertices, indices = np.unique(triangles, return_inverse=True)
    indices = indices.reshape(-1, 3)
    edges = np.stack([indices, np.roll(indices, -1, axis=1)], axis=-1)
    endpoints, edge_ids = np.unique(np.sort(edges.reshape(-1, 2), axis=1),
                                    axis=0, return_inverse=True)
    return vertices, indices, endpoints, edge_ids.reshape(-1, 3)


def quadrature_values(rows, active, eta, evaluate):
    """Evaluate the projected magnetic face measure at the clipped centroid."""
    n = len(rows)
    q = jnp.stack((jnp.linalg.norm(rows[:, 2:4], axis=1),
                   jnp.arctan2(rows[:, 3], rows[:, 2]) % (2*jnp.pi),
                   jnp.full(n, eta % (2*jnp.pi))), axis=1)
    # Padded entries must also be well-defined field queries.
    q = jnp.where(active[:, None], q, jnp.array([.5, 0., 0.]))
    pos, jac, field, magnitude = evaluate(q)
    det = jnp.linalg.det(jac)
    valid = (jnp.all(jnp.isfinite(pos), 1) & jnp.all(jnp.isfinite(jac), (1, 2))
             & jnp.all(jnp.isfinite(field), 1) & jnp.isfinite(magnitude)
             & (magnitude > 0.) & (det > 0.))
    return q, rows[:, -1] * det / q[:, 0] * abs(field[:, 2] / magnitude), valid


def _reference_area(xy, tris, valid):
    vertices = xy[tris]
    areas = cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]) / 2
    return jnp.where(valid, areas, 0.)


class IndexedTopology(NamedTuple):
    waves: tuple
    trace_batches: tuple
    cache_bytes: int


def topology(xy, triangles, mesh, width, *, cache_budget=None):
    """Build immutable local topology once, including a one-triangle vertex halo."""
    groups = [_partition(triangles[i:i + width]) for i in range(0, len(triangles), width)]
    vertices = max(len(g[0]) for g in groups)
    edges = max(len(g[2]) for g in groups)
    sharding = NamedSharding(mesh, P(mesh.axis_names[0]))
    unique = np.unique(triangles)
    batch_size = mesh.size * vertices
    batches = (len(unique) + batch_size - 1) // batch_size
    slots = batches * batch_size
    wave_count = (len(groups) + mesh.size - 1) // mesh.size
    # Charge the tile routes and packed coordinates, the sharded trace
    # results and concatenation scratch, and one plane on each device.
    cache_bytes = (wave_count * batch_size * np.dtype(np.int32).itemsize
                   + slots * (2 * 8 + (mesh.size + 3) * (1 + 7 * 8)))
    reuse = batches < wave_count and (cache_budget is None or cache_bytes <= cache_budget)
    trace_batches = ()
    if reuse:
        ids = np.pad(unique, (0, slots - len(unique)), mode="edge")
        trace_batches = tuple(jax.device_put(xy[ids[i:i + batch_size]].reshape(mesh.size, vertices, 2),
                                             sharding) for i in range(0, slots, batch_size))
    waves = []
    for start in range(0, len(groups), mesh.size):
        points = np.zeros((mesh.size, vertices, 2))
        tris = np.zeros((mesh.size, width, 3), np.int32)
        pairs = np.zeros((mesh.size, edges, 2), np.int32)
        edge_ids = np.zeros_like(tris)
        valid = np.zeros((mesh.size, width), bool)
        routes = np.zeros((mesh.size, vertices), np.int32) if reuse else None
        for i, (ids, local, ends, lookup) in enumerate(groups[start:start + mesh.size]):
            points[i, :len(ids)] = xy[ids]
            points[i, len(ids):] = xy[ids[-1]]
            tris[i, :len(local)] = local
            pairs[i, :len(ends)] = ends
            edge_ids[i, :len(lookup)] = lookup
            valid[i, :len(local)] = True
            if reuse:
                batch, slot = np.divmod(np.searchsorted(unique, ids), batch_size)
                device, vertex = np.divmod(slot, vertices)
                # The cache concatenates each device's consecutive batches.
                addresses = (device * batches + batch) * vertices + vertex
                routes[i, :len(ids)] = addresses
                routes[i, len(ids):] = addresses[-1]
        wave = tuple(jax.device_put(x, sharding) for x in (points, tris, pairs, edge_ids, valid))
        waves.append((*wave, jax.device_put(routes, sharding) if reuse else None))
    return IndexedTopology(tuple(waves), trace_batches, cache_bytes if reuse else 0)


def _lookup_observations(ids, good, values):
    return good.reshape(-1)[ids], values.reshape(-1, values.shape[-1])[ids]


class IndexedKernels:
    def __init__(self, evaluator, options, mesh, tiles):
        self.mesh = mesh
        self.evaluator = evaluator
        self.bisections = options.bisections
        self.hop = 2 * np.pi / options.planes
        self.trace_midpoint = _make(evaluator, options.trace_substeps, midpoint=True, stop_at_midpoint=True)
        quads, owners, bb0, bb1 = tiles
        self.index = TileCandidates(bb0, bb1)
        points = np.zeros((len(quads), 4, 2))
        for i, q in enumerate(quads):
            points[i, :len(q)] = q
        self.quads = jnp.asarray(points)
        self.owners = jnp.asarray(owners)
        self.counts = jnp.asarray([len(q) for q in quads])
        # Every factory is scoped to a single build and one frozen field.
        self.observations = _batch(self._observe, mesh)
        spec = P(mesh.axis_names[0])
        self._lookup = jax.jit(jax.shard_map(_lookup_observations, mesh=mesh,
                                             in_specs=(spec, P(), P()), out_specs=(spec, spec)))
        self.crossings = _batch(self._crossings, mesh)
        self.reference_area = _batch(_reference_area, mesh)
        self.bisect = cache(lambda capacity: _batch(partial(self._bisect, capacity), mesh))
        self.prepare = cache(lambda mixed: _batch(partial(self._prepare, mixed), mesh))
        self.left_candidates = cache(lambda cap: _batch(partial(self._left_candidates, cap), mesh))
        self.left_clip = cache(lambda count, cap, nv: _batch(partial(self._left_clip, count, cap, nv), mesh))
        self.right_clip = cache(lambda count: _batch(partial(self._right_clip, count), mesh))
        self.quadrature = cache(lambda count: _batch(partial(self._quadrature, count), mesh))

    def _observe(self, xy, eta):
        radius = jnp.clip(jnp.linalg.norm(xy, axis=1), 1e-10, 1 - 1e-10)
        theta = jnp.arctan2(xy[:, 1], xy[:, 0]) % (2*jnp.pi)
        seeds = jnp.stack((radius, theta, jnp.broadcast_to(eta % (2*jnp.pi), radius.shape)), axis=1)
        results, diagnostics = [], []
        for sign in (-1, 1):
            delta = jnp.full_like(radius, sign*self.hop)
            result, diag = self.trace_midpoint(seeds, delta, jnp.inf, -jnp.inf, 0., 6.)
            results.append(result)
            diagnostics.append(diag)
        (inside_l, left), (inside_r, right) = results
        values = jnp.column_stack((xy, left[:, :2], right[:, :2], left[:, 2] + right[:, 2]))
        return inside_l & inside_r, values, jnp.stack(diagnostics)

    @staticmethod
    def _crossings(pairs, good):
        mask = good[pairs[:, 0]] != good[pairs[:, 1]]
        return mask, mask.sum()

    def _bisect(self, capacity, pairs, mask, good, values, eta):
        ids, _ = _packed(mask, capacity)
        a, b = pairs[ids].T
        inside = jnp.where(good[a], a, b)
        outside = jnp.where(good[a], b, a)
        initial = jnp.array([jnp.inf, -jnp.inf, 0., 0.])

        def step(i, state):
            inner, outer, diag = state
            mid = (inner[:, :2] + outer) / 2
            valid, val, current = self._observe(mid, eta)
            diag = jnp.stack((jnp.minimum(diag[0], current[:, 0].min()),
                              jnp.maximum(diag[1], current[:, 1].max()),
                              jnp.maximum(diag[2], current[:, 2].max()),
                              jnp.maximum(diag[3], current[:, 3].max())))
            return jnp.where(valid[:, None], val, inner), jnp.where(valid[:, None], outer, mid), diag

        inner, _, diag = jax.lax.fori_loop(0, self.bisections, step,
                                            (values[inside], values[outside, :2], initial))
        # Each valid crossing has a unique ID. Padded copies use the drop index.
        active = jnp.arange(capacity) < mask.sum()
        by_edge = jnp.zeros((len(pairs), 7)).at[jnp.where(active, ids, len(pairs))].set(inner, mode="drop")
        return by_edge, diag

    @staticmethod
    def _prepare(mixed, tris, valid, values, *boundary):
        points = values[tris]
        if mixed:
            edge_ids, good, crossing, edge_values = boundary
            alternating = jnp.stack((points, edge_values[edge_ids]), axis=2).reshape(-1, 6, 7)
            present = jnp.stack((good[tris], crossing[edge_ids]), axis=2).reshape(-1, 6)
            order = jax.vmap(lambda p: jnp.nonzero(p, size=4, fill_value=0)[0])(present)
            polygon = jnp.take_along_axis(alternating, order[:, :, None], axis=1)
            points = polygon[:, jnp.array([[0, 1, 2], [0, 2, 3]])].reshape(-1, 3, 7)
            valid = (valid[:, None] & (present.sum(1)[:, None] >= jnp.array([3, 4]))).ravel()
        active = valid & (cross(points[:, 1, :2] - points[:, 0, :2],
                                points[:, 2, :2] - points[:, 0, :2]) > 2e-18)
        return points, active

    def _left_candidates(self, capacity, points, active):
        lands = points[:, :, 2:4]
        tile, n = jax.vmap(lambda x: self.index.query(x.min(0), x.max(0), capacity))(lands)
        n = jnp.where(active, n, 0)
        return tile, n, jnp.stack((n.max(), n.sum()))

    def _left_clip(self, size, capacity, nv, points, tile, n):
        slots, active = _packed(jnp.arange(tile.shape[1])[None, :] < n[:, None], size)
        parent, column = jnp.divmod(slots, tile.shape[1])
        left = tile[parent, column]
        data = points[parent]
        initial = jnp.zeros((nv, 3)).at[:3].set(jnp.eye(3))

        def one(land, q, count):
            return clip_polygon(initial, jnp.int64(3), land[:, 2:4], q, count, land[:, :2])

        polys, counts, _, _, overflow = jax.vmap(one)(data, self.quads[left], self.counts[left])
        footprints = polys @ data[:, :, 4:6]
        mask = jnp.arange(nv)[None, :] < counts[:, None]
        low = jnp.where(mask[:, :, None], footprints, jnp.inf).min(1)
        high = jnp.where(mask[:, :, None], footprints, -jnp.inf).max(1)
        valid = active & (counts >= 3)
        right, nr = jax.vmap(lambda a, b: self.index.query(a, b, capacity))(
            jnp.where(valid[:, None], low, 0.), jnp.where(valid[:, None], high, 0.))
        nr = jnp.where(valid, nr, 0)
        return parent, left, polys, counts, right, nr, jnp.stack((nr.max(), nr.sum(), (active & overflow).any()))

    def _right_clip(self, size, points, parent, left, polys, counts, right, nr):
        slots, active = _packed(jnp.arange(right.shape[1])[None, :] < nr[:, None], size)
        prev, column = jnp.divmod(slots, right.shape[1])
        tile = right[prev, column]
        fan = parent[prev]
        data = points[fan]
        _, _, area, bary, overflow = jax.vmap(clip_polygon)(polys[prev], counts[prev], data[:, :, 4:6],
                                                            self.quads[tile], self.counts[tile], data[:, :, :2])
        emit = active & (area > 1e-16)
        centre = jnp.einsum('bi,bij->bj', bary, data)
        rows = jnp.column_stack((self.owners[left[prev]], self.owners[tile], centre, area))
        return rows, fan, emit, jnp.stack((emit.sum(), (active & overflow).any()))

    def _quadrature(self, size, rows, fan, emit, area_ref, eta):
        index, active = _packed(emit, size)
        r = rows[index]
        # The last partial wave has a mesh-dependent number of output rows.
        # Use the same compiled vector width for every centroid. Rounding here
        # affects the SVD that selects discrete sites for nonlinear face flux.
        width = 32
        pad = (-len(r)) % width
        batches = jnp.pad(r, ((0, pad), (0, 0))).reshape(-1, width, r.shape[1])
        masks = jnp.pad(active, (0, pad)).reshape(-1, width)
        def evaluate_batch(args):
            rows_batch, mask = args
            return quadrature_values(rows_batch, mask, eta, self.evaluator.fn)
        q, mu, valid = jax.lax.map(evaluate_batch, (batches, masks))
        q, mu, valid = q.reshape(-1, 3)[:len(r)], mu.ravel()[:len(r)], valid.ravel()[:len(r)]
        covered = jnp.zeros_like(area_ref).at[fan].add(jnp.where(emit, rows[:, -1], 0.))
        error = abs(covered - area_ref)
        bad = (error > 1e-14) & (error > 1e-10 * area_ref)
        fields = jnp.column_stack((r[:, :2], q, r[:, 4:9], mu))
        return fields, jnp.stack((active.sum(), (~valid & active).any(), bad.any()))

    def _trace_check(self, diagnostics):
        diag = np.asarray(diagnostics).reshape(-1, 4)
        messages = ("", "Invalid continuous geometry/field", "Nonpositive chart Jacobian",
                    "B^eta zero or sign change", "Wall root residual", "Invalid wall incidence",
                    "Non-hit endpoint outside wall")
        if np.any(diag[:, 3]):
            raise ValueError(messages[int(diag[:, 3].max())])
        self.evaluator.beta_min = min(self.evaluator.beta_min, diag[:, 0].min())
        self.evaluator.beta_max = max(self.evaluator.beta_max, diag[:, 1].max())
        if self.evaluator.beta_min * self.evaluator.beta_max <= 0:
            raise ValueError(messages[3])

    def plane_observations(self, batches, eta):
        """Trace the distinct source vertices at the existing RK4 batch width."""
        results = []
        for xy in batches:
            good, values, diag = self.observations(xy, eta)
            self._trace_check(diag)
            results.append((good, values))
        # Share a compact table for just this plane. The tile lookups that
        # follow are device-local, so each cache is sent just once.
        replicated = NamedSharding(self.mesh, P())
        return tuple(jax.device_put(jnp.concatenate(chunks, axis=1), replicated)
                     for chunks in zip(*results, strict=True))

    def assemble(self, wave, plane, eta, observations=None):
        xy, tris, pairs, edge_ids, valid, routes = wave
        if observations is None:
            good, values, diag = self.observations(xy, eta)
            self._trace_check(diag)
        else:
            good, values = self._lookup(routes, *observations)
        crossing, count = self.crossings(pairs, good)
        mixed = int(_maxima(count))
        if mixed:
            border, diag = self.bisect(_size(mixed))(pairs, crossing, good, values, eta)
            self._trace_check(diag)
            fans, active = self.prepare(True)(tris, valid, values, edge_ids, good, crossing, border)
        else:
            fans, active = self.prepare(False)(tris, valid, values)
            # A wholly ineligible triangle with no crossing emits no rows.
            active = active & jnp.take_along_axis(good, tris[:, :, 0], axis=1)
        area_ref = self.reference_area(xy, tris, valid)
        left_capacity, right_capacity, vertices = 16, 16, 12
        while True:
            tile, n, diag = self.left_candidates(left_capacity)(fans, active)
            nl, total = _maxima(diag)
            if nl > left_capacity:
                left_capacity = _size(nl)
                continue
            args = self.left_clip(_size(total), right_capacity, vertices)(fans, tile, n)
            nr, total_right, over = _maxima(args[-1])
            if over or nr > right_capacity:
                vertices *= 2 if over else 1
                right_capacity = max(right_capacity, _size(nr))
                continue
            rows, fan, emit, diag = self.right_clip(_size(total_right))(fans, *args[:-1])
            nrows, over = _maxima(diag)
            if not over:
                break
            vertices *= 2
        if mixed:
            fan = fan // 2
        compact, diag = self.quadrature(_size(nrows))(rows, fan, emit, area_ref, eta)
        stats = np.asarray(diag)
        if np.any(stats[:, 1]):
            raise ValueError("Invalid frozen field or metric")
        if np.any(stats[:, 2]):
            raise ArithmeticError(("Incomplete bulk triangle coverage", plane))
        return [jax.device_put(np.asarray(s.data)[0, :int(n)].copy(), s.device)
                for s, n in zip(compact.addressable_shards, stats[:, 0], strict=True) if n]
