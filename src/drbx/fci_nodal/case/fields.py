"""Construct the shared numerical evaluators directly from the device inputs."""

from dataclasses import dataclass

import numpy as np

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
        resolution=options.resolution, makegrid_currents=options.makegrid_currents)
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
    if nfp % options.field_filter.nfp or field.nfp % options.field_filter.nfp:
        raise ValueError("The filter span must contain whole metric and field periods")
    reference = ContinuumMmsReference(metric, field, b0)
    arm = EtaFilterArm(reference, options.field_filter, identity, options.table_grid)
    reference.eta_filter_arm = arm
    reference._metric_batch = _filtered_metric_batch(reference, arm)
    table = arm.table()
    return Fields(metric, table, Evaluator.from_objects(metric, table),
                  ScriptsGeometryProvider(AutodiffCurvatureReference(reference)), float(b0))
