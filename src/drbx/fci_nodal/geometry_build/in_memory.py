"""Construct just the source quadrature needed by the parallel operators."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np

from .clip_entry import entry
from .clipping import triangle_range_numpy
from .compiled_clipping import triangle_range
from .clipping_primitives import cross
from .compiled_fieldline_tracer import compiled
from .compiled_polygons import Polygons
from .context import layout_context
from .indexed import IndexedGeometry
from .numerics import face_quadrature, observe
from .rays import Rays


def source_band(xy, triangles, resolution, rings, angles):
    band = np.min(np.linalg.norm(xy[triangles], axis=2), axis=1) >= (resolution - rings) / resolution - 1e-12
    if np.count_nonzero(band) != 2 * rings * angles:
        raise ValueError('Production source disk does not match the polygon band')
    return band


class _BatchRays(Rays):
    """Discard dense histories after extracting each compiled batch's half-hop samples."""

    def observe(self, xy, k, hop):
        batch = self.ev.trace_batch_size
        if len(xy) <= batch:
            return super().observe(xy, k, hop)
        good = np.empty(len(xy), bool)
        maps = np.empty((len(xy), 2, 2))
        arcs = np.empty(len(xy))
        for lo in range(0, len(xy), batch):
            chunk = slice(lo, lo + batch)
            good[chunk], maps[chunk], arcs[chunk] = super().observe(xy[chunk], k, hop)
        return good, maps, arcs


def _source_faces(options, ns, evaluator, polygons, k):
    rays = _BatchRays(copy(evaluator), options.trace_substeps)
    observed = observe(ns, rays, k, options.angular_subdivisions, options.bisections)
    xy, triangles = observed['xy'], observed['tris']
    band = source_band(xy, triangles, ns['N'], options.polygon_rings,
                       options.angular_subdivisions * ns['N'])
    data = entry(observed, polygons)
    clip = triangle_range_numpy if polygons is None else triangle_range
    data['clip_topology_capture'] = False
    covered = np.zeros(len(triangles))
    rows = []
    for lo in range(0, len(triangles), 8):
        hi = min(lo + 8, len(triangles))
        if band[lo:hi].all():
            continue
        leaf = clip(data, (lo, hi))
        np.add.at(covered, leaf['source_triangle'], leaf['areas'])
        keep = ~band[leaf['source_triangle']]
        if not keep.any():
            continue
        q, mu = face_quadrature(ns, evaluator, k, leaf)
        record = leaf['records'][keep]
        q = q[keep]
        q[:, 2] %= 2 * np.pi
        rows.append(np.column_stack((record[:, :2], q, record[:, 4:9], mu[keep])))

    vertices = xy[triangles[~band]]
    area = cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]) / 2
    error = np.abs(covered[~band] - area)
    bad = (error / area > 1e-10) & (error > 1e-14)
    if np.any(bad):
        raise ArithmeticError(('Incomplete bulk triangle coverage', k, np.flatnonzero(~band)[bad]))
    return np.concatenate(rows) if rows else np.empty((0, 11))


def build_indexed_geometry(options, *, evaluator, polygon_faces, polygon_wall,
                           memory_budget_bytes=None):
    """Build virtual field-period faces and physical wall rows without temporary files.

    The owner shares the immutable field, layout and compiled programs. Each active
    plane retains its own ray diagnostics and clip state. Dense observations for the
    indexed interior are transient. Persistent ray checkpoints belong to the polygon
    tracer.
    """
    import jax

    if not jax.config.x64_enabled:
        raise ValueError('Indexed geometry requires JAX float64')
    n = options.resolution
    p = options.field_periods if options.symmetry == 'nfp' else 1
    if options.symmetry not in ('none', 'nfp') or options.field_periods <= 0:
        raise ValueError('Invalid field symmetry or field-period count')
    if n <= 0 or n != options.planes or n % p:
        raise ValueError('Cubic layout requires E=N divisible by the replication count')
    if not 2 <= options.polygon_rings < n:
        raise ValueError('The polygon band must leave a positive inner radius')
    if min(options.angular_subdivisions, options.geometry_capacity, options.trace_substeps) < 1:
        raise ValueError('Geometry capacities must be positive')
    if options.field_filter is None or evaluator.filter_spec != options.field_filter:
        raise ValueError('Indexed geometry requires the configured filtered field')
    if evaluator.filter_spec.nfp != options.field_periods:
        raise ValueError('Field table and geometry field-period counts differ')
    ev = copy(evaluator)
    ev.capacity = options.geometry_capacity
    ev._evaluate = ev.fn
    ev.beta_min, ev.beta_max, ev.max_u = np.inf, -np.inf, 0.
    ev.trace_batch_size = getattr(evaluator, 'trace_batch_size', 128)
    ns = layout_context(n)
    planes = n // p
    workers = min(planes, options.workers)
    # The caller's remaining budget already excludes the live polygon arrays.
    used = 0
    # Both trace directions retain device-returned and concatenated cubic histories.
    bytes_per_ray = 4 * options.trace_substeps * 4 * 3 * 8
    clip_workspace = 1024 * n * n * options.angular_subdivisions
    polygons = Polygons() if options.compiled_clipping else None

    def assemble(plane):
        return _source_faces(options, ns, ev, polygons, plane)

    source = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Submit one wave at a time so completed futures cannot retain unaccounted planes.
        lo = 0
        while lo < planes:
            count = min(workers, planes - lo)
            if memory_budget_bytes is not None:
                room = memory_budget_bytes - used
                if room < clip_workspace + bytes_per_ray:
                    raise MemoryError(f'Indexed geometry needs at least {clip_workspace + bytes_per_ray} '
                                      f'additional bytes for a source plane, available {room}')
                while clip_workspace + bytes_per_ray * ev.trace_batch_size > room:
                    ev.trace_batch_size = max(1, ev.trace_batch_size // 2)
                workspace = clip_workspace + bytes_per_ray * ev.trace_batch_size
                count = min(count, room // workspace)
            compiled(ev, ev.trace_batch_size, options.trace_substeps)
            for face_rows in pool.map(assemble, range(lo, lo + count)):
                used += face_rows.nbytes
                if memory_budget_bytes is not None and used > memory_budget_bytes:
                    raise MemoryError(f'Indexed source rows need {used} bytes, available {memory_budget_bytes}')
                source.append(face_rows)
            lo += count
    return IndexedGeometry(options, ns['P'], polygon_faces, polygon_wall, source)
