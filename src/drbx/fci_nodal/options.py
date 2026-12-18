"""Caller-owned settings for the supported runtime and builders."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ._metric_contract import DEFAULT_BASE_FIT, DEFAULT_SPLINE_FIT
from .evaluators.eta_filtered_field import DEFAULT_TABLE_GRID, EtaFilterSpec


CONDUCTING_WALL = 'conducting_wall'
FLOATING_WALL = 'floating_wall'
WALL_LAW_NAMES = (CONDUCTING_WALL, FLOATING_WALL)
DEFAULT_POLYGON_TRACE_SUBSTEPS = 16
DEFAULT_AMPERE_PRECONDITIONER = "shifted"
WALL_FLAT_TEMPERATURE = 'wall_flat_temperature'
PRESCRIBED_WALL_HEAT_FLUX = 'prescribed_wall_heat_flux'
FIELD_PROFILE_NAMES = (WALL_FLAT_TEMPERATURE, PRESCRIBED_WALL_HEAT_FLUX)


def validate_dt_scale(value):
    if type(value) not in (int, float) or not 0 < value <= 1:
        raise ValueError("[mms] dt_scale must be a finite number in (0, 1]")


def validate_face_record_chunk(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("[mms] face_record_chunk must be a positive integer")


def validate_mms_device(device, launch_mode):
    if device not in ("cpu", "gpu"):
        raise ValueError("[mms] device must be 'cpu' or 'gpu'")
    if device == "gpu" and launch_mode != "local":
        raise ValueError("[mms] GPU runs require local launch mode")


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
        value = self.first_milestone_resolution
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError('first_milestone_resolution must be a positive integer or None')

    def check_manufactured(self):
        if (self.tau, self.mu, self.rho_star, self.beta_hat, self.nu, self.chi, self.D) != (
                1., 1836., .00045, 19.29, .0027, MMS_CHI, MMS_D):
            raise ValueError('The manufactured solution is prepared for the default [physics] values')

    def check_cpu_device_capacity(self, available):
        if self.owner_count > available:
            raise ValueError(f'owner_count={self.owner_count} needs that many CPU devices; '
                             f'set cpu_device_count={self.owner_count} for the case worker or '
                             f'XLA_FLAGS=--xla_force_host_platform_device_count={self.owner_count} before importing JAX')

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
    """Scientific inputs to the shared map and filtered field."""

    makegrid_path: Path
    vessel_path: Path | None = None
    makegrid_currents: tuple[float, ...] | None = DEFAULT_HSX_QHS_MAKEGRID_CURRENTS
    resolution: tuple[int, int, int] = (16, 16, 16)
    reference_magnetic_field: float | None = None
    field_filter: EtaFilterSpec | None = EtaFilterSpec()
    table_grid: tuple[int, int, float] = DEFAULT_TABLE_GRID
    bfield_toroidal: str = "compact_hermite_c3"
    filter_map: bool = False
    base_fit: tuple[int, int, int, int] = DEFAULT_BASE_FIT
    spline_fit: tuple[float, int] = DEFAULT_SPLINE_FIT

    def __post_init__(self):
        mesh, degree, poloidal, toroidal = self.base_fit
        if any(type(x) is not int or x < 1 for x in self.base_fit) or mesh < max(degree + 1, 2 * max(poloidal, toroidal) + 1):
            raise ValueError("geometry.base_fit requires a grid large enough for its radial degree and mode counts")
        h, nphi = self.spline_fit
        if not np.isfinite(h) or h <= 0:
            raise ValueError(f"geometry.spline_fit cell width must be positive, got {h}")
        # The coarse fit uses nphi // 2 cells and needs at least degree + 1 = 6 of them.
        if type(nphi) is not int or nphi < 12 or nphi % 2:
            raise ValueError(f"geometry.spline_fit toroidal cell count must be an even integer of at least 12, "
                             f"got {nphi}")
        nu, nv, ne = self.resolution
        if nu < 3 or nv < 3 or ne < 4 or nv % 2:
            raise ValueError("Metric normalization needs at least (3, 4, 4) cells and even poloidal resolution")
        if type(self.filter_map) is not bool:
            raise ValueError("filter_map must be a boolean")
        if self.filter_map and self.field_filter is None:
            raise ValueError("filter_map requires a field filter")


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
    trace_substeps: int = DEFAULT_POLYGON_TRACE_SUBSTEPS
    trace_batch_size: int | None = None
    eta_planes: int | None = None

    @property
    def planes(self):
        return self.resolution if self.eta_planes is None else self.eta_planes

    def __post_init__(self):
        if self.symmetry not in ("nfp", "none") or self.field_periods < 1:
            raise ValueError("Expected nfp or none and positive physical field periods")
        if self.resolution <= self.rings or self.rings < 2:
            raise ValueError("The source disk needs two certified rings and a positive inner radius")
        if type(self.planes) is not int or self.planes < 4:
            raise ValueError("eta_planes must be an integer of at least four")
        if self.planes % self.copies:
            raise ValueError("Eta planes must divide into whole copies")
        if self.trace_sizing_workers < 1:
            raise ValueError("Trace sizing needs a positive worker count")
        if type(self.trace_substeps) is not int or self.trace_substeps < 1:
            raise ValueError("[geometry] polygon_trace_substeps must be a positive integer")
        if self.trace_batch_size is not None and (type(self.trace_batch_size) is not int or self.trace_batch_size < 1):
            raise ValueError("[geometry] polygon_trace_batch_size must be a positive integer")

    def numerical_options(self):
        options = asdict(self)
        options.pop("trace_batch_size")
        # Keep the existing case and trace identity when both grid sizes agree.
        if self.planes == self.resolution:
            options.pop("eta_planes")
        return options

    @property
    def copies(self):
        return self.field_periods if self.symmetry == "nfp" else 1

    @property
    def source_planes(self):
        return self.planes // self.copies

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
        base = 1_200_000 if self.resolution == 48 else 2_200_000
        # The ray ledger covers all source planes, including partial multiples of N.
        return (base * self.planes + self.resolution - 1) // self.resolution


DEFAULT_POLYROUTE_OPTIONS = PolygonBuildOptions()
