"""TOML interface for the nodal parallel and perpendicular manufactured case."""

from __future__ import annotations

import json
from ._metric_contract import DEFAULT_BASE_FIT, DEFAULT_SPLINE_FIT
from .options import (
    DEFAULT_AMPERE_PRECONDITIONER, DEFAULT_POLYGON_TRACE_SUBSTEPS, FIELD_PROFILE_NAMES, FLOATING_WALL, WALL_LAW_NAMES,
    RuntimeOptions, validate_dt_scale, validate_face_record_chunk, validate_mms_device,
)
from dataclasses import asdict, dataclass, field, fields, make_dataclass
from math import isfinite
from pathlib import Path

@dataclass(frozen=True)
class NodalConfig:
    case_dir: Path
    resolution: int
    symmetry: str
    field_periods: int
    initial_state: Path | None = None
    owners: int = 1
    threads: int = 2
    memory_budget_bytes: int | None = None
    build_devices: int = 1
    eta_planes: int | None = None

    def __post_init__(self):
        if self.initial_state is not None:
            raise ValueError("fci_nodal needs a physical initial-state loader and layout validation "
                             "to accept initial_state. This entry starts from manufactured data.")
        if min(self.resolution, self.field_periods) < 1:
            raise ValueError("resolution and field_periods must be positive")
        if self.owners < 1:
            raise ValueError("[fci_nodal] owners must be a positive integer")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("[fci_nodal] threads must be a positive integer")


@dataclass(frozen=True)
class GeometryConfig:
    makegrid_path: Path
    vessel_path: Path
    makegrid_currents: tuple[float, ...]
    rings: int
    resolution: tuple[int, int, int]
    polygon_trace_substeps: int = DEFAULT_POLYGON_TRACE_SUBSTEPS
    polygon_trace_batch_size: int | None = None
    base_fit: tuple[int, int, int, int] = DEFAULT_BASE_FIT
    spline_fit: tuple[float, int] = DEFAULT_SPLINE_FIT


@dataclass(frozen=True)
class FieldFilterConfig:
    max_harmonic_per_period: int
    samples_per_period: int
    table_grid: tuple[int, int, float]
    filter_map: bool = False


@dataclass(frozen=True)
class MmsConfig:
    field_profile: str = "wall_flat_temperature"
    wall_law: str = "floating_wall"
    max_steps: int | None = None
    stop_after_first: bool = False
    capture_static_rhs: bool = False
    launch_mode: str = "local"
    rank_rss_limit_bytes: int | None = None
    run_timeout_seconds: float | None = None
    rank_command: tuple[str, ...] | None = None
    rank_index_env: str | None = None
    collectives_interface: str | None = None
    segment_wall_seconds: float | None = None
    segment_steps: int | None = None
    checkpoint_interval_seconds: float | None = None
    face_record_chunk: int | None = None
    device: str = "auto"
    ampere_rtol: float = 2e-13
    ampere_preconditioner: str = DEFAULT_AMPERE_PRECONDITIONER
    dt_scale: float = 1.0

    def __post_init__(self):
        from .mms.restart import segment_controls

        segment_controls(vars(self))
        validate_dt_scale(self.dt_scale)
        validate_face_record_chunk(self.face_record_chunk)
        if self.device != "auto":
            validate_mms_device(self.device, self.launch_mode)
        if self.field_profile not in FIELD_PROFILE_NAMES or self.wall_law not in WALL_LAW_NAMES:
            raise ValueError("[mms] requires wall_flat_temperature or prescribed_wall_heat_flux and wall_law conducting_wall or floating_wall")
        if not 0 < self.ampere_rtol < 1 or self.ampere_preconditioner not in ("shifted", "plane"):
            raise ValueError("[mms] ampere_rtol must lie in (0, 1) and ampere_preconditioner be 'shifted' or 'plane'")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("[mms] max_steps must be positive")
        if self.launch_mode not in ("local", "per_owner", "scheduler"):
            raise ValueError("[mms] launch_mode must be local, per_owner or scheduler")
        if self.rank_rss_limit_bytes is not None and self.rank_rss_limit_bytes <= 0:
            raise ValueError("[mms] rank_rss_limit_bytes must be positive")
        timeout = self.run_timeout_seconds
        if timeout is not None and (timeout <= 0 or not isfinite(timeout)):
            raise ValueError("[mms] run_timeout_seconds must be positive and finite")


def gpu_visible():
    """Whether JAX finds a GPU, asked in a child process so that this one holds no GPU memory."""
    import os
    import subprocess
    import sys
    from importlib.util import find_spec

    if os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not any(
            find_spec(f"jax_cuda{version}_plugin") for version in (12, 13)):
        return False
    env = dict(os.environ, JAX_PLATFORMS="cuda", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    return subprocess.run([sys.executable, "-c", "import jax; jax.devices('gpu')"], env=env,
                          capture_output=True).returncode == 0


PHYSICS = ("tau", "mu", "rho_star", "beta_hat", "nu", "chi", "D")
PhysicsConfig = make_dataclass("PhysicsConfig", [(f.name, f.type, field(default=f.default))
                               for f in fields(RuntimeOptions) if f.name in PHYSICS], frozen=True)


@dataclass(frozen=True)
class PhysicalConfig:
    center: tuple[float, float]
    width: float
    amplitude: tuple[float, float, float] = (.5, 0., 0.)
    background: tuple[float, float, float] = (1., 1., 1.)
    steps: int | None = None
    end_time: float | None = None
    wall_law: str = FLOATING_WALL
    device: str = "cpu"
    history_every: int | None = None
    restart: Path | None = None

    def __post_init__(self):
        if (self.steps is None) == (self.end_time is None):
            raise ValueError("[physical] needs exactly one of steps and end_time")
        if not (self.steps is None or self.steps > 0) or not (self.end_time is None or self.end_time > 0) or not self.width > 0:
            raise ValueError("[physical] steps, end_time and width must be positive")
        if min(b + min(a, 0.) for a, b in zip(self.amplitude, self.background)) <= 0:
            raise ValueError("[physical] density and temperatures must stay positive")
        if self.wall_law not in WALL_LAW_NAMES:
            raise ValueError("[physical] wall_law must be conducting_wall or floating_wall")
        validate_mms_device(self.device, "local")
        if not (self.history_every is None or self.history_every > 0):
            raise ValueError("[physical] history_every must be positive")
        if self.restart is not None and not (self.restart/"step.json").is_file():
            raise ValueError(f"[physical] restart needs a saved history step, got {self.restart}")


def tables():
    return {"fci_nodal": NodalConfig, "geometry": GeometryConfig, "field_filter": FieldFilterConfig,
            "mms": MmsConfig, "physics": PhysicsConfig, "physical": PhysicalConfig}


def resolve_case_options(config):
    from .geometry_build import GeometryOptions
    from .operator_build.perp import PerpendicularBuildOptions
    from .operator_build.parallel import ParallelBuildOptions
    from .case import CaseOptions
    from .case._rank_launch import scheduler_options
    from .options import MetricOptions, PolygonBuildOptions
    from .evaluators.eta_filtered_field import EtaFilterSpec

    run, geometry = config["fci_nodal"], config["geometry"]
    field, mms = config["field_filter"], config["mms"]
    limits = mms.rank_rss_limit_bytes is not None or mms.run_timeout_seconds is not None
    if limits and mms.launch_mode == "local":
        raise ValueError("[mms] rank RSS and timeout options require launch_mode = 'per_owner'")
    scheduler_options(asdict(mms), owners=True)
    spec = EtaFilterSpec(max_harmonic_per_period=field.max_harmonic_per_period,
                         nfp=run.field_periods, samples_per_period=field.samples_per_period)
    if not geometry.makegrid_currents:
        raise ValueError("[geometry] makegrid_currents must list the device coil currents")
    if config.get("physical") and not any(config["physics"].chi[:5]):
        raise ValueError("[physical] takes its time step from the n, Te, Ti, Vi and Ve diffusion bounds, "
                         "so one of the first five [physics] chi entries must be positive")
    metric = MetricOptions(makegrid_path=geometry.makegrid_path, vessel_path=geometry.vessel_path,
                           makegrid_currents=geometry.makegrid_currents, resolution=geometry.resolution,
                           field_filter=spec, table_grid=field.table_grid, filter_map=field.filter_map,
                           base_fit=geometry.base_fit, spline_fit=geometry.spline_fit)
    layout = dict(resolution=run.resolution, symmetry=run.symmetry, field_periods=run.field_periods)
    polygon = PolygonBuildOptions(**layout, rings=geometry.rings, field_filter=spec,
                                  eta_planes=run.eta_planes,
                                  trace_substeps=geometry.polygon_trace_substeps,
                                  trace_batch_size=geometry.polygon_trace_batch_size)
    partitioned = GeometryOptions.for_polygon(polygon)
    q = ParallelBuildOptions(**layout, eta_planes=polygon.planes, filter_spec=spec,
                             owners=run.owners)
    p = PerpendicularBuildOptions(**layout, n_eta=polygon.planes,
                     makegrid_currents=metric.makegrid_currents, bfield_toroidal=metric.bfield_toroidal,
                     eta_filter=spec, table_grid=field.table_grid,
                     map_periods=run.field_periods, covered_periods=run.field_periods)
    runtime = RuntimeOptions(**layout, owner_count=run.owners, cpu_device_count=run.owners,
                             **asdict(config["physics"]))
    options = CaseOptions(metric=metric, polygon=polygon, geometry=partitioned,
                          parallel=q, perpendicular=p, runtime=runtime, owners=run.owners,
                          stage_threads=run.threads, memory_budget_bytes=run.memory_budget_bytes,
                          build_devices=run.build_devices)
    runtime.check_cpu_device_capacity(runtime.cpu_device_count)
    if mms.stop_after_first:
        runtime.check_first_milestone(run.resolution)
    return options


def _verify_publication(case_dir, options):
    from .case.pipeline import settings
    from .case.storage import CaseReader

    path = case_dir / "case.nc"
    if not path.is_file():
        raise ValueError(f"No published case at {case_dir}. Run drbx build with this deck first.")
    with CaseReader(path) as reader:
        if reader.metadata["scientific_settings"] != settings(options):
            raise ValueError("Built case scientific settings differ from the deck")
        reader.verify_all()
    return path


def build(config, say, *, verify_only=False):
    from .case import build_case
    from .evaluators.magnetic_field_evaluator import Dataset, _scalar_int

    case_dir = config["fci_nodal"].case_dir.resolve()
    options = resolve_case_options(config)
    if verify_only:
        manifest = _verify_publication(case_dir, options)
        say(f"verified {manifest}")
        return manifest
    for path in (options.metric.makegrid_path, options.metric.vessel_path):
        if not path.is_file():
            raise ValueError(f"Missing device input: {path}")
    # The metric worker and the perpendicular stage reject these only minutes into the build.
    with Dataset(str(options.metric.makegrid_path)) as grid:
        periods, groups = _scalar_int(grid, "nfp"), _scalar_int(grid, "nextcur")
    if (periods, groups) != (config["fci_nodal"].field_periods, len(options.metric.makegrid_currents)):
        raise ValueError(f"The MAKEGRID file has nfp = {periods} and {groups} coil groups; the deck needs "
                         "[fci_nodal] field_periods and [geometry] makegrid_currents to match")
    manifest = build_case(options, case_dir)
    say(f"published {manifest}")
    return manifest


def run(config, say):
    from .case import run_mms
    from .case._rank_launch import SCHEDULER_OPTIONS
    from .mms.restart import segment_controls

    case_dir = config["fci_nodal"].case_dir.resolve()
    options = resolve_case_options(config)
    if physical := config.get("physical"):
        from .case import run_physical
        _verify_publication(case_dir, options)

        result = run_physical(case_dir, dict(runtime=options.runtime, physical=asdict(physical), device=physical.device),
                              stage_threads=options.stage_threads)
        say(f"advanced {result['steps']} steps to t={result['time']:.6g} in {case_dir / 'physical_run'}")
        return
    mms = config["mms"]
    run_options = dict(runtime=options.runtime, field_profile=mms.field_profile, wall_law=mms.wall_law,
                       max_steps=mms.max_steps, stop_after_first=mms.stop_after_first,
                       capture_static_rhs=mms.capture_static_rhs, ampere_rtol=mms.ampere_rtol,
                       ampere_preconditioner=mms.ampere_preconditioner, dt_scale=mms.dt_scale)
    run_options.update(launch_mode=mms.launch_mode,
                       rank_rss_limit_bytes=mms.rank_rss_limit_bytes,
                       run_timeout_seconds=mms.run_timeout_seconds)
    if mms.launch_mode == "scheduler":
        run_options.update({key: getattr(mms, key) for key in SCHEDULER_OPTIONS})
    run_options.update(segment_controls(vars(mms)))
    device = mms.device
    selection = "override"
    if device == "auto":
        if mms.launch_mode != "local":
            device, selection = "cpu", "auto, ranked launch"
        elif options.owner_parts != 1:
            device, selection = "cpu", "auto, multiple owners"
        elif gpu_visible():
            device, selection = "gpu", "auto, visible JAX GPU"
        else:
            device, selection = "cpu", "auto, no visible JAX GPU"
    if mms.face_record_chunk is not None:
        run_options["face_record_chunk"] = mms.face_record_chunk
    elif device == "cpu":
        run_options["face_record_chunk"] = 131072
    if device == "gpu":
        run_options["device"] = device
    run_options["device_selection"] = selection
    result = run_mms(case_dir, run_options, stage_threads=options.stage_threads, build_options=options)
    if result.get("paused"):
        say(f"paused after {result['steps']} steps at t={result['time']:.6g}; run again to resume")
        raise SystemExit(3)
    stage = "mms_run"
    say(f"advanced {result['steps']} MMS steps to t={result['time']:.6g} in {case_dir / stage}")
