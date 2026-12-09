"""Ordered tile intersections and curved polygon moments on the build mesh."""

from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from ...geometry_build.compiled_polygons import clip_polygon, cross, flat_moment
from ...geometry_build.tile_candidates import TileCandidates


def _mapped(fn, mesh):
    if mesh is None:
        return jax.jit(fn)
    partition = P(mesh.axis_names[0])
    return jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=partition,
                                 out_specs=partition, check_vma=False))


def curved_coordinates(xy, sectors, resolution):
    radius = jnp.linalg.norm(xy, axis=-1)
    angle = jnp.arctan2(xy[..., 1], xy[..., 0]) % (2 * jnp.pi)
    sector = jnp.clip(jnp.searchsorted(sectors, angle, side='right') - 1, 0, len(sectors) - 2)
    a, b = sectors[sector], sectors[sector + 1]
    c = jnp.cos((b - a) / 2) / jnp.cos(angle - (a + b) / 2)
    slope = resolution / c - (resolution - 1)
    corrected = slope * radius + (resolution - 1) * (c - 1)
    inside = radius <= (resolution - 1) / resolution * c + 2e-12
    edge = (abs(angle - a) < 2e-12) | (abs(angle - b) < 2e-12)
    corrected = jnp.where(inside | edge, radius, corrected)
    scale = jnp.where(radius == 0., 1., corrected / jnp.where(radius == 0., 1., radius))
    return xy * scale[..., None], jnp.where(inside, 1., slope * scale)


class PolygonQuadrature:
    """The device owns all intersections and quadrature of one source triangle."""

    def __init__(self, shared, resolution, mesh):
        tiles, owners, bounds = shared.arc_tiles()
        self.mesh = mesh
        self.devices = mesh.size if mesh is not None else 1
        self.resolution = resolution
        self.index = TileCandidates(bounds.bb0, bounds.bb1)
        quads = np.zeros((len(tiles), 4, 2))
        for i, tile in enumerate(tiles):
            quads[i, :len(tile)] = tile
        self.quads = jnp.asarray(quads)
        self.owners = jnp.asarray(owners)
        self.counts = jnp.asarray([len(q) for q in tiles])
        self.barycentric = jnp.asarray(shared.BQ)
        self.weights = jnp.asarray(shared.WQ)
        self.sectors = {kind: jnp.asarray(shared.sectors(kind)) for kind in ('half', 'plane')}
        # The flat interior lies inside the apothem of every transformed sector.
        self.interior = {kind: (resolution - 1) / resolution *
                         np.cos(np.diff(np.asarray(sectors)).max() / 2)
                         for kind, sectors in self.sectors.items()}
        self._clip_kernel = lru_cache(maxsize=48)(self._make_clip_kernel)
        self._moment_kernel = lru_cache(maxsize=3)(self._make_moment_kernel)

    def _moment(self, vertices, count, xy, kind, curved):
        def integrate():
            def fan(i, carry):
                tri = vertices[jnp.array([0, i, i + 1])]
                coeff = self.barycentric @ tri
                mapped, jac = curved_coordinates(coeff @ xy, self.sectors[kind], self.resolution)
                t = tri @ xy
                w = self.weights * jac * cross(t[1] - t[0], t[2] - t[0])
                a, bary, point = carry
                return a + w.sum(), bary + w @ coeff, point + w @ mapped

            area, bary, point = jax.lax.fori_loop(1, count - 1, fan,
                (jnp.float64(0.), jnp.zeros(3, jnp.float64), jnp.zeros(2, jnp.float64)))
            return area, bary / area, point / area

        def linear():
            area, bary = flat_moment(vertices, count, xy)
            return area, bary, bary @ xy

        return jax.lax.cond(curved, integrate, linear)

    def _make_moment_kernel(self, kind, outer_ring_only):
        def one(xy):
            radius = jnp.max(jnp.linalg.norm(xy, axis=1))
            curved = (radius > (self.resolution - 1) / self.resolution + 1e-12
                      if outer_ring_only else radius >= self.interior[kind])
            return self._moment(jnp.eye(3), 3, xy, kind, curved)

        return _mapped(lambda batch: jax.lax.map(one, batch), self.mesh)

    def triangle_moments(self, xy, kind, *, outer_ring_only=False):
        """Areas, reference barycentres and physical centroids in input order."""
        if not len(xy):
            return np.empty(0), np.empty((0, 3)), np.empty((0, 2))
        width = 32 * self.devices
        blocks = []
        for start in range(0, len(xy), width):
            block = xy[start:start + width]
            padded = np.pad(block, ((0, width-len(block)), (0, 0), (0, 0)), mode="edge")
            result = self._moment_kernel(kind, outer_ring_only)(padded)
            blocks.append(tuple(np.asarray(a)[:len(block)] for a in result))
        return tuple(np.concatenate(v) for v in zip(*blocks))

    def _make_clip_kernel(self, reach, candidate_capacity, row_capacity, vertex_capacity, repair):
        def run(ids, triangles, maps):
            # Both intersections start with a triangle. Each convex clipping edge
            # adds at most one vertex in exact arithmetic. Overflow retries also
            # cover a near-degenerate floating-point polygon.
            initial = jnp.zeros((vertex_capacity, 3), jnp.float64).at[:3].set(jnp.eye(3))
            row_ids = jnp.zeros((row_capacity, 4), jnp.int64)
            measurements = jnp.zeros((row_capacity, 6), jnp.float64)
            polygons = jnp.zeros((row_capacity, vertex_capacity, 3), jnp.float64)
            diagnostics = jnp.zeros(3, jnp.int64)  # rows emitted, candidates, vertex overflow

            def triangle(i, state):
                xy, lands = triangles[i], maps[i]
                radius = jnp.max(jnp.linalg.norm(xy, axis=1))
                curved = radius > ((self.resolution - 1) / self.resolution + 1e-12)
                if repair:
                    curved = radius >= self.interior['half']
                landing = lands[:, int(reach == 2)]
                left, nl = self.index.query(landing.min(0), landing.max(0), candidate_capacity)

                def note_candidate(st, n):
                    rid, values, poly, diag = st
                    return rid, values, poly, diag.at[1].max(n)

                def store(st, l, r, vertices, count):
                    rid, values, polys, diag = st
                    j = diag[0]
                    area, bary, centroid = self._moment(vertices, count, xy, 'half', curved)
                    rid = rid.at[j].set(jnp.array([ids[i], self.owners[l], self.owners[r], count]), mode='drop')
                    values = values.at[j].set(jnp.concatenate((area[None], bary, centroid)), mode='drop')
                    return rid, values, polys.at[j].set(vertices, mode='drop'), diag.at[0].add(1)

                def clip_left(j, st):
                    l = left[j]
                    lp, ln, area, _, over = clip_polygon(initial, jnp.int64(3), landing,
                                                         self.quads[l], self.counts[l], xy)
                    st = (*st[:3], st[3].at[2].max(over.astype(jnp.int64)))
                    if reach != 0:
                        return jax.lax.cond(area > 1e-16,
                            lambda s: store(s, l, l, lp, ln), lambda s: s, st)

                    def clip_right(st):
                        points = lp @ lands[:, 1]
                        valid = jnp.arange(vertex_capacity) < ln
                        low = jnp.where(valid[:, None], points, jnp.inf).min(0)
                        high = jnp.where(valid[:, None], points, -jnp.inf).max(0)
                        right, nr = self.index.query(low, high, candidate_capacity)

                        def each(k, st):
                            r = right[k]
                            rp, rn, a, _, over = clip_polygon(lp, ln, lands[:, 1],
                                                              self.quads[r], self.counts[r], xy)
                            st = (*st[:3], st[3].at[2].max(over.astype(jnp.int64)))
                            return jax.lax.cond(a > 1e-16,
                                lambda s: store(s, l, r, rp, rn), lambda s: s, st)

                        return jax.lax.fori_loop(0, jnp.minimum(nr, candidate_capacity), each,
                                                 note_candidate(st, nr))

                    return jax.lax.cond(ln >= 3, clip_right, lambda s: s, st)

                return jax.lax.fori_loop(0, jnp.minimum(nl, candidate_capacity), clip_left,
                                         note_candidate(state, nl))

            def step(i, st):
                return jax.lax.cond(ids[i] >= 0, lambda st: triangle(i, st), lambda st: st, st)

            rid, values, polys, diag = jax.lax.fori_loop(0, len(ids), step,
                (row_ids, measurements, polygons, diagnostics))
            return rid, values, polys, diag[None, :]

        return _mapped(run, self.mesh)

    def triangle_chunks(self, reach, ids, products, measure, *, face_field=None, face_frame=None):
        width = 32 * self.devices
        capacities = (32, 32 * 24, 12)
        for offset in range(0, len(ids), width):
            indices = np.asarray(ids[offset:offset + width])
            xy = products['xy'][indices]
            moments = ()
            if measure is not None:
                # Use the original curved rule only for source triangles in the outer ring.
                moments = zip(*self.triangle_moments(xy, 'half', outer_ring_only=True))
            if reach == 3:
                yield moments, ()
                continue
            pad = width - len(indices)
            placed = (np.pad(indices, (0, pad), constant_values=-1),
                      np.pad(xy, ((0, pad), (0, 0), (0, 0))),
                      np.pad(products['maps'][indices], ((0, pad), (0, 0), (0, 0), (0, 0))))
            while True:
                candidates, rows, vertices = capacities
                result = self._clip_kernel(reach, candidates, rows, vertices, measure is None)(*placed)
                diag = np.asarray(result[-1])
                required_rows, required_candidates, vertex_overflow = diag.max(0)
                if required_rows <= rows and required_candidates <= candidates and not vertex_overflow:
                    break
                capacities = (max(candidates, 1 << (int(required_candidates)-1).bit_length()),
                              max(rows, 1 << (int(required_rows)-1).bit_length()),
                              vertices * (2 if vertex_overflow else 1))

            if not diag[:,0].any():
                yield moments, ()
                continue
            if face_field is not None:
                extra = []
                for name in ('arcs','parent'):
                    part = products[name][indices]
                    extra.append(np.pad(part,((0,pad),)+((0,0),)*(part.ndim-1)))
                face, flux, parent, ext = face_field.face_kernel(result[0],result[1],result[3],
                    placed[0],placed[2],*extra,np.broadcast_to(face_frame,(width,3)))
                ext = np.asarray(ext)
                if not ext[:,3].all():
                    raise ValueError('Invalid field on polygon face quadrature points')
                from ._rays import merge_extrema
                merge_extrema(face_field.evaluator,(ext[:,0].min(),ext[:,1].max(),ext[:,2].max()))
                blocks = []
                for parts in zip(face.addressable_shards,flux.addressable_shards,parent.addressable_shards):
                    shard = (parts[0].index[0].start or 0) // rows
                    n = int(diag[shard,0])
                    if n:
                        blocks.append(tuple(part.data[:n] for part in parts))
                yield moments, blocks
                continue

            packed = []
            for shards in zip(*(a.addressable_shards for a in result[:3])):
                shard_number = (shards[0].index[0].start or 0) // rows
                n = int(diag[shard_number, 0])
                if not n:
                    continue
                # CPU results already finish on the host. Copy only the valid rows
                # so the packed output does not keep the padded buffers alive.
                if shards[0].device.platform == 'cpu':
                    rid, value, poly = (np.asarray(s.data)[:n].copy() for s in shards)
                else:
                    rid, value, poly = (np.asarray(s.data[:n]) for s in shards)
                radius = np.clip(np.linalg.norm(value[:, 4:], axis=1), 1e-10, 1 - 1e-10)
                theta = np.arctan2(value[:, 5], value[:, 4]) % (2*np.pi)
                q = np.column_stack((radius, theta, np.full(n, 0. if measure is None else measure)))
                for row, (idx, left, right, nv) in enumerate(rid):
                    owners = (left, right) if reach == 0 else (left,)
                    packed.append((idx, owners, value[row, 0], value[row, 1:4], q[row], poly[row, :nv]))
            yield moments, packed
