"""Connect pure geometry and caller-owned local products in bundle stage order."""

from ...geometry_build.clipping_primitives import area_centroid, cross, inpoly, tiles as build_tiles
from ...geometry_build.dual_cells import build as build_cells
from ...geometry_build.compiled_fieldline_tracer import TRACE_SCHEME_REVISION
from dataclasses import replace
from functools import lru_cache, partial
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import numpy as np
from scipy.special import roots_legendre

from . import assemble_joint, audit_tiling, build_joint_geometry, classify
from . import close_tiny_gaps, diagnostics, diagnostics_joint
from . import geometry_plane, joint, merge, mesh, partition_baseline, gap_centroid_trace_audit
from . import footprint_repair, prepare_children, project, quadrature_plane, refine, trace_plane
from ...evaluators.eta_filtered_field import EtaFilterTable
from ...evaluators.jax_metric_evaluator import JaxMetricEvaluator
from ._rays import RayCache, STEPS, fan_chunks, key, sample
from . import _geometry, _polygon_kernels
from ._classes import point_in_segments, segment_in_cell
from ._repair import edges, seeds
from ._support import in_triangles, relative, stats
from ...geometry_build.trace_evaluator import Evaluator

BITS = np.array([[1, 1], [1, 0], [0, 1], [0, 0]], bool)
FIELDS = ['maps', 'arcs', 'wallhit', 'hitell']


class PolygonState(dict):
    """Arrays and reports shared by the numerical stages of a single build.

    Hierarchical keys identify the stage and plane. Array reads return references
    so slicing a single member never copies the other columns.
    """

    def __init__(self, budget=None):
        super().__init__()
        self.budget = budget
        self.retained_bytes = 0
        self.sizes = {}

    def __setitem__(self, key, value):
        if self.budget is not None:
            size = _product_bytes(value)
            self.require(size - self.sizes.get(key, 0), str(key))
            self.retained_bytes += size - self.sizes.get(key, 0)
            self.sizes[key] = size
        super().__setitem__(key, value)

    def require(self, extra, work):
        if self.budget is not None and self.retained_bytes + extra > self.budget:
            raise MemoryError(f'Polygon {work} requires approximately {self.retained_bytes + extra} '
                              f'bytes with retained products, available {self.budget} bytes')

    def save(self, key, **columns):
        self[key] = {name: np.asarray(value) for name, value in columns.items()}

    def load(self, key, fields=None):
        columns = self[key]
        return columns if fields is None else {name: columns[name] for name in fields}

    def discard(self, key):
        self.pop(key, None)
        self.retained_bytes -= self.sizes.pop(key, 0)


def _product_bytes(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(_product_bytes(key) + _product_bytes(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return size + sum(_product_bytes(item) for item in value)
    return size


def _polygon_budget(options, metric_payload, table, available):
    if available is None:
        return options, PolygonState()
    # Host samples, filter coefficients, JAX table/metric, and a worker's
    # compiled dense kernels. The largest dispatch has 4 x 128 rays.
    inputs = sum(array.nbytes for array in metric_payload.values()) + table.values.nbytes
    lane = 3 * inputs + (256 << 20) + 4 * 512 * STEPS * 4 * 3 * 8
    # Reserve room for the largest regular seed family, dense returns and row views.
    n = options.resolution
    seeds = max((options.rings + 3) * options.disk_angles, 81 * n,
                (options.rings + 3) * n * options.face_subdivision * 2)
    observation = seeds * STEPS * 4 * 3 * 8 * 4
    minimum = lane + observation
    if minimum > available:
        raise MemoryError(f'One polygon tracing lane requires approximately {minimum} bytes, '
                          f'available {available} bytes')
    # Serial tracing runs on the coordinator. Multiprocessing needs an extra
    # evaluator there for metric quadrature and wall assembly.
    workers = min(options.workers, max(1, (available - observation) // lane - 1))
    lanes = 1 if workers == 1 else workers + 1
    return replace(options, workers=workers), PolygonState(available - lanes * lane)


def _context(state, ev, options, rays, log):
    root = PurePosixPath()
    shared = _polygon_kernels.bind(options, rays.trace_sides)
    N = options.resolution
    TAU = _geometry.TAU
    HOP = TAU/N

    @lru_cache(maxsize=1)
    def build():
        return build_cells(N)

    @lru_cache(maxsize=2)
    def tiles(sub):
        return build_tiles(build()[1], sub)

    gu = SimpleNamespace(P=build()[0].P, build=build, tiles=tiles,
                         cross=cross, inpoly=inpoly,
                         area_centroid=area_centroid,
                         metric=_geometry.metric)

    class Lookup:
        ray = staticmethod(rays.lookup)

        def __init__(self, *fields):
            if fields:
                self.ray = rays.field_reader(*fields)

        def observation(self, ref, k):
            transform = shared.transform
            xy,_=transform(np.asarray(ref)[None],'half');q=seeds(xy,(k+1)*HOP)[0];z=[self.ray(tuple(q),s*HOP) for s in [-1,1]];tau=[]
            for zz in z:tau.append(None if zz is None else abs((zz['wall'][2]-q[2]+np.pi)%TAU-np.pi)/HOP if zz['hit'] else 1.)
            return q,z,tau

    x8,w8=roots_legendre(8);x8=(x8+1)/2;w8=w8/2;u8=x8[:,None];v8=x8[None,:];BQ8=np.stack([np.broadcast_to(1-u8,(8,8)),np.broadcast_to(u8*(1-v8),(8,8)),np.broadcast_to(u8*v8,(8,8))],-1).reshape(-1,3);WQ8=(w8[:,None]*w8[None,:]*u8).ravel()

    triangles = None
    if rays._pool is not None:
        triangles = partial(_polygon_kernels.triangle_chunks, rays._pool,
                            options, options.workers)

    def fan_blocks(blocks, eta, barycentric, weights):
        if rays._pool is not None:
            return fan_chunks(rays._pool, options, blocks, eta, barycentric, weights)
        return (geometry_plane.fan_flux_block(shared, ev, block, eta, barycentric, weights)
                for block in blocks)

    return SimpleNamespace(
        **vars(shared), triangle_chunks=triangles, fan_chunks=fan_blocks, N=N, NP=options.source_planes, TAU=TAU, HOP=HOP,
        SUB=options.face_subdivision, RINGS=options.rings, copies=options.copies,
        period_angle=options.period_angle, disk_angles=options.disk_angles,
        BISECT=options.bisections, wall_bisections=options.wall_bisections,
        root=root, evaluator=ev, gu=gu, plane_archive=rays.plane_archive,
        Lookup=Lookup, book=rays.book, trace_cached=rays.trace_cached,
        trace_sides=rays.trace_sides, plane_charged=rays.plane_charged,
        check_projection_budget=rays.check_projection_budget,
        load=state.load, save=state.save, dump=state.__setitem__, report=state.__getitem__,
        has=state.__contains__, discard=state.discard, require=state.require, log=log, relative=relative,
        key=key, sample=sample, seeds=seeds, edges=edges,
        BITS=BITS, FIELDS=FIELDS, BQ8=BQ8, WQ8=WQ8, stats=stats,
        point_in_segments=point_in_segments, segment_in_cell=segment_in_cell,
        in_triangles=in_triangles, supplemental_ray_budget=options.supplemental_ray_budget,
        merge_fraction=options.merge_fraction,
        trace_sizing_workers=options.trace_sizing_workers,
    )


def _bind_stages(context):
    def lane(name, module, *dependencies):
        context.out = context.root/name
        return module.bind(context, *dependencies)

    meshes = lane('base_polygon', mesh)
    classification = lane('base_polygon', classify)
    trace = lane('base_polygon', trace_plane, meshes['midpoint_mesh'], meshes['plane_mesh'],
                 classification['midpoint_observe'], classification['clip_class'],
                 classification['clip_plane_seeded_wall'], classification['plane_seeds'])
    project_stage = lane('polygon_repair', project)
    post = lane('polygon_repair', footprint_repair)
    joint_stage = lane('polygon_repair', joint)
    diagnostic = lane('base_polygon', diagnostics)


    return SimpleNamespace(
        trace_plane=trace['main'],
        geometry_plane=lane('base_polygon', geometry_plane),
        quadrature_plane=lane('base_polygon', quadrature_plane, meshes['midpoint_mesh'])['main'],
        select_refinement=diagnostic['select_refinement'], diagnostics=diagnostic['main'],
        refine=lane('base_polygon', refine, meshes['plane_mesh'], classification['clip_plane_seeded_wall']),
        partition_baseline=lane('partition_audit', partition_baseline)['main'], gap_centroid_trace_audit=lane('polygon_repair', gap_centroid_trace_audit),
        prepare_children=lane('polygon_repair', prepare_children, project_stage['remainder']),
        joint_project=joint_stage['project'],
        joint_bisect=joint_stage['bisect'],
        joint_partition=joint_stage['partition'], audit_tiling=lane('polygon_repair', audit_tiling),
        close_tiny_gaps=lane('polygon_repair', close_tiny_gaps, project_stage['remainder'])['main'],
        build_joint_geometry=lane('polygon_repair', build_joint_geometry)['main'],
        assemble_joint=lane('polygon_repair', assemble_joint)['main'],
        diagnostics_joint=lane('polygon_repair', diagnostics_joint, post['stats'])['main'],
        merge=lane('polygon_repair', merge)['main'], repaired_tiling_audit=post['main'], ray_ledger=context.book,
        log=context.log,
    )


def _make_evaluator(metric_payload, field_spec, field_values, u_max, options):
    # Only the fitted metric and numeric table samples cross the spawn boundary.
    metric = JaxMetricEvaluator.from_cache_payload(metric_payload)
    field = EtaFilterTable(field_values, field_spec, u_max)
    return Evaluator.from_objects(metric, field, options)


def build_polygon(options, *, checkpoint_dir, metric_evaluator, field_table, input_identity, memory_budget_bytes=None,
                  replay_only=False, log=print):
    """Build repaired face and merged physical wall rows on the coordinating process."""
    root = PurePosixPath()
    metric_payload = metric_evaluator.to_cache_payload()
    options, state = _polygon_budget(options, metric_payload, field_table, memory_budget_bytes)
    ev = Evaluator.from_objects(JaxMetricEvaluator.from_cache_payload(metric_payload), field_table, options)
    worker_evaluator = partial(_make_evaluator, metric_payload, field_table.spec, field_table.values,
                               field_table.u_max, options)
    identity = dict(input=input_identity, polygon=options.numerical_options(),
                    field_filter=field_table.spec.as_dict(), dense_steps=STEPS,
                    trace_scheme_revision=TRACE_SCHEME_REVISION)
    rays = RayCache(Path(checkpoint_dir), options, _polygon_kernels.trace, identity=identity, replay_only=replay_only,
                    check_memory=state.require if memory_budget_bytes is not None else None)
    try:
        with rays.tracing(worker_evaluator):
            stages = _bind_stages(_context(state, ev, options, rays, log))

            def run_plane(name, plane):
                with rays.plane_archive(name, plane):
                    getattr(stages, name)(plane)
                log(f'{name} plane {plane} complete; ledger {rays.book()["new_rays"]}/{rays.book()["cap"]}')

            planes = range(options.source_planes)
            base = root / 'base_polygon'
            for plane in planes:
                run_plane('trace_plane', plane)
                run_plane('quadrature_plane', plane)
                state.discard(base / f'plane_data/wall_quad_{plane}')
            for plane in planes:
                run_plane('geometry_plane', plane)
            stages.select_refinement()
            for plane in planes:
                run_plane('refine', plane)
            for plane in planes:
                if state[base / f'refinement_{plane}']['rebuild_planes']:
                    run_plane('geometry_plane', plane)
            stages.diagnostics()
            # Keep only the source-plane inputs consumed by repair and final diagnostics.
            for plane in planes:
                for sign in (-1, 1):
                    state.discard(base / f'arrays/plane_seeded_wall_rows_{plane}_{sign}')
                state.discard(base / f'arrays/phi_{plane}')
            state.discard(base / 'wall_interpolation')
            stages.partition_baseline()
            for phase in ('gap_centroid_trace_audit', 'prepare_children'):
                for plane in planes:
                    run_plane(phase, plane)
            stages.joint_project()
            for phase in ('joint_bisect', 'joint_partition'):
                for plane in planes:
                    run_plane(phase, plane)
            stages.audit_tiling(discover=True)
            stages.close_tiny_gaps()
            stages.audit_tiling()
            for plane in planes:
                run_plane('build_joint_geometry', plane)
            stages.assemble_joint()
            repaired = root / 'polygon_repair'
            for plane in planes:
                state.discard(base / f'arrays/geometry_{plane}')
                state.discard(base / f'plane_data/interpolation_{plane}')
                state.discard(base / f'plane_data/midpoint_trace_vertices_{plane}')
                state.discard(repaired / f'arrays/geometry_N{options.resolution}_{plane}')
                state.discard(repaired / f'arrays/joint_edges_N{options.resolution}_{plane}')
                state.discard(repaired / f'arrays/midpoints_N{options.resolution}_{plane}')
            stages.diagnostics_joint()
            stages.merge()
            stages.repaired_tiling_audit()
            arrays = root / 'polygon_repair' / 'arrays'
            faces = state[arrays / f'polygon_geometry_N{options.resolution}']['faces']
            wall = state[arrays / f'merged_N{options.resolution}_c{options.merge_fraction:g}']['wall']
            rays.check_replay_complete()
            return faces, wall
    finally:
        rays.close()
