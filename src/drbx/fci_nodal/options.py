"""Caller-owned settings for the supported runtime and builders."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .evaluators.eta_filtered_field import DEFAULT_TABLE_GRID, EtaFilterSpec


CONDUCTING_WALL = 'conducting_wall'
FLOATING_WALL = 'floating_wall'
WALL_LAW_NAMES = (CONDUCTING_WALL, FLOATING_WALL)
WALL_FLAT_TEMPERATURE = 'wall_flat_temperature'
PRESCRIBED_WALL_HEAT_FLUX = 'prescribed_wall_heat_flux'
FIELD_PROFILE_NAMES = (WALL_FLAT_TEMPERATURE, PRESCRIBED_WALL_HEAT_FLUX)


def validate_face_record_chunk(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("[mms] face_record_chunk must be a positive integer")


def validate_mms_device(device, launch_mode, *, owners=1):
    if device not in ("cpu", "gpu"):
        raise ValueError("[mms] device must be 'cpu' or 'gpu'")
    if device == "gpu":
        if launch_mode != "local":
            raise ValueError("[mms] GPU runs require local launch mode")
        if owners != 1:
            raise ValueError("[mms] GPU runs require exactly one owner")


# Coefficients of the manufactured case. Its prepared sources, its wall data and
# the conducting_wall admittance (drb/wall_traction.py) were built for these values.
MMS_CHI = (.01, 400., 11., 5.6, 180., .06)
MMS_D = tuple(float(x) for x in np.array([1., 1.2, 1.4, 0., 0., .8])*1e-5)


@dataclass(frozen=True)
class RuntimeOptions:
    tau: float = 1.
    mu: float = 1836.
    rho_star: float = .00045
    beta_hat: float = 19.29
    nu: float = .0027
    chi: tuple[float, ...] = MMS_CHI
    D: tuple[float, ...] = MMS_D
    owner_count: int = 1
    resolution: int | None = None
    symmetry: str | None = None
    field_periods: int | None = None
    cpu_device_count: int = 1
    single_owner_from_resolution: int | None = 32
    first_milestone_resolution: int | None = 16

    def __post_init__(self):
        object.__setattr__(self, 'chi', tuple(map(float, self.chi)))
        object.__setattr__(self, 'D', tuple(map(float, self.D)))
        if min(self.tau, self.mu, self.rho_star, self.beta_hat) <= 0 or self.nu < 0:
            raise ValueError('tau, mu, rho_star and beta_hat must be positive and nu nonnegative')
        if len(self.chi) != 6 or len(self.D) != 6 or min(self.chi + self.D) < 0:
            raise ValueError('chi and D need six nonnegative entries (n, Te, Ti, Vi, Ve, vorticity)')
        if self.owner_count < 1:
            raise ValueError('owner_count must be positive')
        if self.symmetry not in (None, 'nfp', 'none'):
            raise ValueError('symmetry must be nfp or none')
        if self.resolution is not None and self.resolution < 1:
            raise ValueError('resolution must be positive')
        if self.field_periods is not None and self.field_periods < 1:
            raise ValueError('field_periods must be positive')
        if type(self.cpu_device_count) is not int or self.cpu_device_count < 1:
            raise ValueError('cpu_device_count must be a positive integer')
        for name in ('single_owner_from_resolution', 'first_milestone_resolution'):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f'{name} must be a positive integer or None')

    def check_manufactured(self):
        if (self.tau, self.mu, self.rho_star, self.beta_hat, self.nu, self.chi, self.D) != (
                1., 1836., .00045, 19.29, .0027, MMS_CHI, MMS_D):
            raise ValueError('The manufactured solution is prepared for the default [physics] values')

    def check_cpu_device_capacity(self, available):
        if self.owner_count > available:
            raise ValueError(f'owner_count={self.owner_count} needs that many CPU devices; '
                             f'set cpu_device_count={self.owner_count} for the case worker or '
                             f'XLA_FLAGS=--xla_force_host_platform_device_count={self.owner_count} before importing JAX')

    def check_mms_owner_count(self, resolution, owners):
        threshold = self.single_owner_from_resolution
        if threshold is not None and resolution >= threshold and owners != 1:
            raise ValueError(f'N{threshold} and higher use one owner only')

    def check_first_milestone(self, resolution):
        allowed = self.first_milestone_resolution
        if allowed is not None and resolution != allowed:
            raise ValueError(f'First-milestone control is resolution {allowed} only')


# Defaults used by the staged HSX metric builder.
HSX_QHS_MAIN_CURRENT_AMPERES = 10722.0
DEFAULT_HSX_QHS_MAKEGRID_CURRENTS = (
    (HSX_QHS_MAIN_CURRENT_AMPERES,) * 6 + (0.0,) * 6
)
@dataclass(frozen=True, kw_only=True)
class MetricOptions:
    """Locked HSX inputs, with all file paths supplied by the caller.

    For the table, supply a metric_cache_path and field_table_dir. A None
    field_filter uses the raw field. makegrid_sha256 may be supplied from a
    verified input manifest; otherwise the table builder hashes the file.
    The metric uses the fixed spline fit and exact level-set planes.
    """

    makegrid_path: Path
    vessel_path: Path | None = None
    metric_cache_dir: Path | None = None
    makegrid_currents: tuple[float, ...] | None = DEFAULT_HSX_QHS_MAKEGRID_CURRENTS
    resolution: tuple[int, int, int] = (16, 16, 16)
    reference_magnetic_field: float | None = None
    rebuild_metric_cache: bool = False
    metric_cache_path: Path | None = None
    field_table_dir: Path | None = None
    field_filter: EtaFilterSpec | None = EtaFilterSpec()
    table_grid: tuple[int, int, float] = DEFAULT_TABLE_GRID
    bfield_toroidal: str = "compact_hermite_c3"
    makegrid_sha256: str | None = None
    filter_map: bool = False

    def __post_init__(self):
        if type(self.filter_map) is not bool:
            raise ValueError("filter_map must be a boolean")
        if self.filter_map and self.field_filter is None:
            raise ValueError("filter_map requires a field filter")

    def numerical_options(self):
        settings = asdict(self)
        if not self.filter_map:
            del settings["filter_map"]
        return settings

    def filtered_map_identity(self):
        from ._metric_contract import FILTERED_MAP_CONSTRUCTION

        if not self.filter_map:
            return {}
        return dict(plane_construction=FILTERED_MAP_CONSTRUCTION,
                    metric_toroidal_modes=self.field_filter.max_harmonic_per_period,
                    map_filter_nfp=self.field_filter.nfp)


def boundary_bisection_count(resolution, override=None):
    count = (12 if resolution == 16 else 10) if override is None else override
    if type(count) is not int or count < 0:
        raise ValueError(f'boundary bisections must be a nonnegative integer, got {count!r}')
    return count


@dataclass(frozen=True)
class PolygonBuildOptions:
    resolution: int = 16
    field_periods: int = 4
    symmetry: str = "nfp"
    rings: int = 9
    field_filter: EtaFilterSpec | None = None
    boundary_bisections: int | None = None
    wall_bisections: int = 12
    ray_budget: int | None = None
    supplemental_ray_budget: int = 2000
    merge_fraction: float = .1
    trace_sizing_workers: int = 127
    workers: int = 1

    def __post_init__(self):
        if self.symmetry not in ("nfp", "none") or self.field_periods < 1:
            raise ValueError("Expected nfp or none and positive physical field periods")
        if self.resolution <= self.rings or self.rings < 2:
            raise ValueError("The source disk needs two certified rings and a positive inner radius")
        if self.resolution % self.copies:
            raise ValueError("Eta planes must divide into whole copies")
        if self.trace_sizing_workers < 1:
            raise ValueError("Trace sizing needs a positive worker count")
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError("Polygon workers must be a positive integer")

    def numerical_options(self):
        settings = asdict(self)
        settings.pop("workers")
        return settings

    @property
    def copies(self):
        return self.field_periods if self.symmetry == "nfp" else 1

    @property
    def source_planes(self):
        return self.resolution // self.copies

    @property
    def period_angle(self):
        return (2 * np.pi) / self.copies

    @property
    def face_subdivision(self):
        return max(4, self.resolution // 4)

    @property
    def disk_angles(self):
        return 4 * self.resolution

    @property
    def bisections(self):
        return boundary_bisection_count(self.resolution, self.boundary_bisections)

    @property
    def max_rays(self):
        if self.ray_budget is not None:
            return self.ray_budget
        return 1_200_000 if self.resolution == 48 else 2_200_000


DEFAULT_POLYROUTE_OPTIONS = PolygonBuildOptions()
