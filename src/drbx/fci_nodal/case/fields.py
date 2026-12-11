"""Construct the shared numerical evaluators directly from the device inputs."""

from dataclasses import dataclass
from io import BytesIO
import json

import numpy as np

from ..evaluators.eta_filtered_field import EtaFilterSpec, EtaFilterTable
from ..evaluators.metric_evaluator import MetricEvaluator
from ..evaluators.magnetic_field import Evaluator
from ..evaluators.magnetic_field_evaluator import bfield_evaluator_from_makegrid
from ..evaluators.metric_fitting import build_metric_evaluator
from ..operator_build.perp.curvature_reference import AutodiffCurvatureReference
from ..operator_build.perp.eta_filter import EtaFilterArm, _filtered_metric_batch
from ..operator_build.perp.reference import ContinuumMmsReference, ScriptsGeometryProvider


@dataclass
class Fields:
    metric: object
    table: object
    evaluator: Evaluator
    provider: ScriptsGeometryProvider
    reference_field: float


def _reference_field(metric, field, resolution):
    # Use exactly the cell centres of the original full-torus normalization.
    nu, nv, ne = resolution
    nr = ne // metric.nfp
    faces = (np.linspace(0., 1., nu + 1), np.linspace(0., 2 * np.pi, nv + 1),
             metric.eta[0] + np.arange(nr + 1) * metric.period / nr)
    axes = [0.5 * (f[:-1] + f[1:]) for f in faces]
    shape = tuple(map(len, axes))
    from ..build_mesh import current_mesh
    mesh = current_mesh()
    if mesh is not None:
        import jax
        import jax.numpy as jnp
        from ..evaluators.build_coil_field import BuildFieldSampler

        sampler = BuildFieldSampler(metric, field, mesh)
        count = int(np.prod(shape))
        size = max(mesh.size, 1024 // mesh.size * mesh.size)
        batches = []
        for start in range(0, count, size):
            indices = np.unravel_index(np.minimum(np.arange(start, start + size), count - 1), shape)
            points = np.column_stack([axis[index] for axis, index in zip(axes, indices, strict=True)])
            xyz, jacobian = sampler.geometry(jax.device_put(points, sampler.coils.sharding))
            if not bool(jnp.all(jnp.linalg.det(jacobian) > 0)):
                raise ValueError("Nonpositive Jacobian on the normalization grid")
            batches.append(jnp.linalg.norm(sampler.coils(xyz), axis=-1))
        return float(jnp.median(jnp.concatenate(batches)[:count]))
    magnitudes = np.empty(nu * nv * nr)
    for first in range(0, len(magnitudes), 1024):
        stop = min(first + 1024, len(magnitudes))
        indices = np.unravel_index(np.arange(first, stop), shape)
        points = np.column_stack([axis[index] for axis, index in zip(axes, indices, strict=True)])
        magnitudes[first:stop] = metric.evaluate_magnetic_field(points, field).magnitude
    return float(np.median(magnitudes))


def build_fields(options, identity):
    if options.field_filter is None:
        raise ValueError("Nodal tracing requires a filtered field")
    metric, _, spline_field, nfp = build_metric_evaluator(
        makegrid_path=options.makegrid_path, vessel_path=options.vessel_path,
        resolution=options.resolution, makegrid_currents=options.makegrid_currents,
        base_fit=options.base_fit, spline_fit=options.spline_fit)
    if nfp < 1 or options.resolution[2] % nfp:
        raise ValueError("The metric toroidal resolution must span whole field periods")
    if options.filter_map:
        from ..evaluators.map_filter import filter_solved_map

        metric, _ = filter_solved_map(metric, options.field_filter)
    b0 = options.reference_magnetic_field
    if b0 is None:
        b0 = _reference_field(metric, spline_field, options.resolution)
    if not np.isfinite(b0) or b0 <= 0:
        raise ValueError("Reference field must be positive and finite")
    if options.bfield_toroidal == spline_field.toroidal_method:
        field = spline_field
    else:
        del spline_field
        field = bfield_evaluator_from_makegrid(options.makegrid_path, currents=options.makegrid_currents,
                    method="cubic", toroidal_method=options.bfield_toroidal, extrapolate=False)
    return _bind_fields(options, identity, metric, field, b0)


def _bind_fields(options, identity, metric, field, b0, table=None):
    if metric.nfp % options.field_filter.nfp or field.nfp % options.field_filter.nfp:
        raise ValueError("The filter span must contain whole metric and field periods")
    reference = ContinuumMmsReference(metric, field, b0)
    arm = EtaFilterArm(reference, options.field_filter, identity, options.table_grid)
    reference.eta_filter_arm = arm
    reference._metric_batch = _filtered_metric_batch(reference, arm)
    if table is None:
        table = arm.table()
    else:
        arm._table = table
    return Fields(metric, table, Evaluator.from_objects(metric, table),
                  ScriptsGeometryProvider(AutodiffCurvatureReference(reference)), float(b0))


def pack_fields(fields):
    """Freeze both the sampled table and the exact spline coefficients used by the tracer."""
    table = fields.table
    archive = BytesIO()
    np.savez(archive, **fields.metric.to_cache_payload(prefix="metric_"), format_version=np.int32(1),
             reference_field=np.float64(fields.reference_field), spec=json.dumps(table.spec.as_dict()),
             u_max=np.float64(table.u_max), values=table.values, prefiltered=table._coef)
    return archive.getvalue()


def checkpoint_fields(options, identity, tracing, budget, *, expected_digest=None):
    from .budget import field_workspace_bytes
    from ..operator_build.parallel._ray_journal import RayJournal

    def reserve(size):
        budget.require(field_workspace_bytes(options, checkpoint_bytes=size), "Restoring fitted fields")

    payload = RayJournal.read_fit(tracing, identity, expected_digest, reserve=reserve)
    return None if payload is None else restore_fields(options, identity, payload)


def restore_fields(options, identity, payload):
    """Recover the original fitted representation and reconnect the raw-field provider."""
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        if int(data["format_version"]) != 1:
            raise ValueError("Unknown tracing checkpoint fitted evaluator format")
        metric = MetricEvaluator.from_cache_payload(data, prefix="metric_")
        b0 = float(data["reference_field"])
        spec = EtaFilterSpec.from_mapping(json.loads(str(data["spec"])))
        table = EtaFilterTable(data["values"], spec, float(data["u_max"]), metric_evaluator=metric,
                               prefiltered=data["prefiltered"])
    if (not np.isfinite(b0) or b0 <= 0. or spec != options.field_filter
            or (table.nu, table.ntheta, table.u_max) != tuple(options.table_grid)):
        raise ValueError("Tracing checkpoint fitted evaluator differs from the requested field settings")
    field = bfield_evaluator_from_makegrid(options.makegrid_path, currents=options.makegrid_currents,
                method="cubic", toroidal_method=options.bfield_toroidal, extrapolate=False)
    return _bind_fields(options, identity, metric, field, b0, table)
