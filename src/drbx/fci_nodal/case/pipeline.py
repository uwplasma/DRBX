"""Build a nodal case on one coordinating host."""
from dataclasses import asdict
import hashlib
import json

from .._hashing import sha256_file
from .._metric_contract import DEFAULT_BASE_FIT, DEFAULT_SPLINE_FIT


def settings(options):
    """Scientific inputs and layout, independent of paths and worker placement."""
    metric, p, g, q = options.metric, options.polygon, options.geometry, options.parallel
    polygon = {k:v for k,v in p.numerical_options().items()
               if k not in ("trace_sizing_workers", "ray_budget", "supplemental_ray_budget")}
    polygon["nfp"] = polygon.pop("field_periods")
    values = dict(
        metric=dict(resolution=metric.resolution, reference_magnetic_field=metric.reference_magnetic_field,
                    currents=metric.makegrid_currents, bfield_toroidal=metric.bfield_toroidal,
                    field_filter=asdict(metric.field_filter), table_grid=metric.table_grid, filter_map=metric.filter_map),
        polygon=polygon,
        geometry=dict(angular_subdivisions=g.angular_subdivisions, trace_substeps=g.trace_substeps,
                      clip_bisections=g.bisections),
        parallel=dict(support_widths=q.support_widths, expand_widths=q.expand_widths,
                      face_chunk=q.face_chunk, shard_rows=q.shard_rows),
        perpendicular=dict(layout_kind=options.perpendicular.layout_kind,
                           period_counts=options.perpendicular.period_counts),
        owners=options.owners, tau=options.runtime.tau, mu=options.runtime.mu)
    if metric.base_fit != DEFAULT_BASE_FIT:
        values["metric"]["base_fit"] = metric.base_fit
    if metric.spline_fit != DEFAULT_SPLINE_FIT:
        values["metric"]["spline_fit"] = metric.spline_fit
    return json.loads(json.dumps(values))


def source_hashes(options):
    sources = dict(makegrid=options.metric.makegrid_path, vessel=options.metric.vessel_path)
    return {name:sha256_file(path) for name,path in sources.items()}


def field_identity(science, digests):
    encoded = json.dumps([science["metric"], digests["makegrid"], digests["vessel"]],
                         sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def assemble(options, directory):
    from ..build_mesh import build_mesh

    with build_mesh(options.build_devices) as mesh:
        print(f"Build mesh: {mesh.size} local CPU devices, {options.stage_threads} native threads", flush=True)
        return _assemble(options, directory)


def _assemble(options, directory):
    import jax
    import numpy as np

    from .budget import BuildBudget, available_budget, field_workspace_bytes
    from .fields import build_fields, checkpoint_fields, pack_fields
    from ..operator_build.parallel._ray_journal import RayJournal
    from .storage import CaseArrays, CaseWriter
    from ..operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout
    from ..operator_build.parallel.driver import build_polygon
    from ..geometry_build import build_indexed_geometry
    from ..operator_build.parallel.memory import build_parallel
    from ..operators.perp.sbp_owner import SlabLayout

    jax.config.update("jax_enable_x64", True)
    budget = BuildBudget(available_budget(options.memory_budget_bytes))
    science, digests = settings(options), source_hashes(options)
    identity = field_identity(science, digests)
    tracing = directory / "tracing"
    fields = checkpoint_fields(options.metric, identity, tracing, budget)
    if fields is None:
        budget.require(field_workspace_bytes(options.metric), "Metric and field fitting")
        print("Fitting the metric and filtered field", flush=True)
        fields = build_fields(options.metric, identity)
    else:
        print("Restored the fitted metric and field from the tracing checkpoint", flush=True)
    layout = build_zernike_core_ring_layout(options.geometry.resolution, n_eta=options.geometry.planes)
    edges = SlabLayout(layout.n_eta, options.owners).edges
    print("Tracing and assembling polygons", flush=True)
    faces, wall = build_polygon(options.polygon, checkpoint_dir=tracing, make_fit=lambda: pack_fields(fields),
            metric_evaluator=fields.metric, field_table=fields.table, input_identity=identity,
            memory_budget_bytes=budget.remaining("polygon"))
    print("Building indexed geometry", flush=True)
    indexed = build_indexed_geometry(options.geometry, evaluator=fields.evaluator,
            polygon_faces=faces, polygon_wall=wall, memory_budget_bytes=budget.remaining("geometry"))
    from ._wall_rows import save_wall_rows, wall_key, wall_rows
    save_wall_rows(tracing, wall_key(science, digests, RayJournal.fit_digest_at(tracing), options.build_devices),
                   wall_rows(wall))
    del faces, wall
    print("Constructing parallel operators", flush=True)
    parallel = build_parallel(options.parallel, indexed, fields.evaluator, edges,
                              memory_budget_bytes=budget.remaining("parallel"))
    del indexed
    from ..operator_build.perp.memory import build_perpendicular

    print("Constructing perpendicular operators", flush=True)
    perp = build_perpendicular(options.perpendicular, layout, edges, fields.provider,
                               memory_budget_bytes=budget.remaining("perpendicular"))
    # The CPU reference contains the full coil field and a metric-query closure
    # that refers back to the reference. Only the tabulated evaluator is exported.
    import gc

    evaluator, reference_field = fields.evaluator, fields.reference_field
    del fields
    gc.collect()
    from ._wall_data import write_operators

    metadata = dict(scientific_settings=science, sources=digests, fitted_field_sha256=RayJournal.fit_digest_at(tracing),
                    owners=options.owners,
                    resolution=layout.n, eta_planes=layout.n_eta, nodes_per_plane=layout.P,
                    nfp=options.geometry.field_periods, symmetry=options.geometry.symmetry,
                    owner_plane_offsets=list(map(int, edges)), tau=options.runtime.tau, mu=options.runtime.mu,
                    reference_magnetic_field=reference_field)
    print("Finalizing operator layouts", flush=True)
    arrays = CaseArrays(metadata)
    arrays.write("grid/owner_plane_offsets", np.asarray(edges, np.int32))
    write_operators(arrays, options=options.runtime, layout=layout, edges=edges, parallel=parallel,
                    perp=perp, evaluator=evaluator, memory_budget_bytes=budget.remaining("layouts"))
    arrays.wait()
    del parallel, perp, evaluator
    gc.collect()
    print("Writing case.nc", flush=True)
    with CaseWriter(directory/"case.nc", metadata, locked=True) as writer:
        arrays.export(writer)
    return directory/"case.nc"
