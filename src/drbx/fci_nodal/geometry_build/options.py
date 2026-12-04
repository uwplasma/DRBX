"""Resolution, symmetry and numerical controls for source quadrature."""
from __future__ import annotations

from dataclasses import dataclass

from ..evaluators.eta_filtered_field import EtaFilterSpec
from ..options import DEFAULT_POLYROUTE_OPTIONS, PolygonBuildOptions, boundary_bisection_count


@dataclass(frozen=True)
class GeometryOptions:
    symmetry: str = DEFAULT_POLYROUTE_OPTIONS.symmetry
    field_periods: int = DEFAULT_POLYROUTE_OPTIONS.field_periods
    planes: int = DEFAULT_POLYROUTE_OPTIONS.resolution
    resolution: int = DEFAULT_POLYROUTE_OPTIONS.resolution
    field_filter: EtaFilterSpec | None = DEFAULT_POLYROUTE_OPTIONS.field_filter
    angular_subdivisions: int = DEFAULT_POLYROUTE_OPTIONS.disk_angles // DEFAULT_POLYROUTE_OPTIONS.resolution
    trace_substeps: int = 64
    geometry_capacity: int = 128
    compiled_clipping: bool = True
    polygon_rings: int = DEFAULT_POLYROUTE_OPTIONS.rings
    clip_bisections: int | None = None
    workers: int = 1

    def __post_init__(self):
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError('Geometry workers must be a positive integer')

    @classmethod
    def for_polygon(cls, polygon: PolygonBuildOptions, **inputs):
        bisections = polygon.bisections
        requested = inputs.pop('clip_bisections', None)
        if requested is not None and requested != bisections:
            raise ValueError('Geometry clip_bisections must match polygon boundary bisections')
        return cls(resolution=polygon.resolution, planes=polygon.resolution,
                   field_periods=polygon.field_periods, symmetry=polygon.symmetry,
                   field_filter=polygon.field_filter, polygon_rings=polygon.rings,
                   angular_subdivisions=polygon.disk_angles // polygon.resolution,
                   clip_bisections=bisections, **inputs)

    @property
    def bisections(self):
        return boundary_bisection_count(self.resolution, self.clip_bisections)
