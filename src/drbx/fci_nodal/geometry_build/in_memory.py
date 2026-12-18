"""Build canonical bulk quadrature on the case's device mesh."""

from copy import copy

import jax
import numpy as np

from ..build_mesh import current_mesh
from .clipping import tiles
from .clipping_primitives import disk
from .dual_cells import build as build_cells
from .indexed import IndexedGeometry, RowBlocks
from .indexed_kernels import IndexedKernels, topology


def source_band(xy, triangles, resolution, rings, angles):
    band = np.min(np.linalg.norm(xy[triangles], axis=2), axis=1) >= (resolution - rings) / resolution - 1e-12
    if np.count_nonzero(band) != 2 * rings * angles:
        raise ValueError('Production source disk does not match the polygon band')
    return band


def build_indexed_geometry(options, *, evaluator, polygon_faces, polygon_wall,
                           memory_budget_bytes=None):
    """Keep canonical rows on their device and represent field periods virtually."""
    if not jax.config.x64_enabled:
        raise ValueError('Indexed geometry requires JAX float64')
    n = options.resolution
    p = options.field_periods if options.symmetry == 'nfp' else 1
    if options.symmetry not in ('none', 'nfp') or options.field_periods <= 0:
        raise ValueError('Invalid field symmetry or field-period count')
    if n <= 0 or options.planes < 4 or options.planes % p:
        raise ValueError('Layout requires at least four eta planes divisible by the replication count')
    if not 2 <= options.polygon_rings < n:
        raise ValueError('The polygon band must leave a positive inner radius')
    if min(options.angular_subdivisions, options.geometry_capacity, options.trace_substeps) < 1:
        raise ValueError('Geometry capacities must be positive')
    if options.field_filter is None or evaluator.filter_spec != options.field_filter:
        raise ValueError('Indexed geometry requires the configured filtered field')
    if evaluator.filter_spec.nfp != options.field_periods:
        raise ValueError('Field table and geometry field-period counts differ')
    mesh = current_mesh()
    if mesh is None:
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ('work',))
    ev = copy(evaluator)
    ev._evaluate = ev.fn
    ev.beta_min, ev.beta_max = np.inf, -np.inf
    layout, cells = build_cells(n, eta_planes=options.planes)[:2]
    angles = options.angular_subdivisions * n
    xy, _, triangles = disk(n, angles)
    # The polygon stage has already supplied the entire outer band. Vertices
    # needed at its inner seam are included by the bulk triangles' own halos.
    band = source_band(xy, triangles, n, options.polygon_rings, angles)
    triangles = triangles[~band]
    tile_grid = tiles(cells, n, options.angular_subdivisions)
    per_triangle = 24 * 1024  # candidate, clip and packed-quadrature workspace estimate
    # Tile boundaries follow source triangles, independently of the physical mesh.
    width = min(options.geometry_capacity, max(1, len(triangles)))
    if memory_budget_bytes is not None:
        width = min(width, memory_budget_bytes // (per_triangle * mesh.size))
        if width < 1:
            raise MemoryError("Indexed geometry requires room for one triangle per device")
    wave_bytes = per_triangle * width * mesh.size
    cache_budget = None if memory_budget_bytes is None else memory_budget_bytes - wave_bytes
    indexed = topology(xy, triangles, mesh, width, cache_budget=cache_budget)
    kernels = IndexedKernels(ev, options, mesh, tile_grid)
    sharding = indexed.waves[0][0].sharding
    source, used = [], 0
    for plane in range(options.planes // p):
        eta = jax.device_put(np.full(mesh.size, (plane + 1) * kernels.hop), sharding)
        observations = None
        if indexed.trace_batches and (
            memory_budget_bytes is None or used + wave_bytes + indexed.cache_bytes <= memory_budget_bytes
        ):
            observations = kernels.plane_observations(indexed.trace_batches, eta)
        blocks = []
        for wave in indexed.waves:
            if memory_budget_bytes is not None:
                room = memory_budget_bytes - used - wave_bytes
                if room < 0:
                    raise MemoryError(f"Indexed source rows and next wave exceed {memory_budget_bytes} available bytes")
                if room < indexed.cache_bytes:
                    observations = None
            new = kernels.assemble(wave, plane, eta, observations)
            used += sum(block.nbytes for block in new)
            blocks.extend(new)
        del observations
        source.append(RowBlocks(blocks, 11))
    return IndexedGeometry(options, layout.P, polygon_faces, polygon_wall, source)
