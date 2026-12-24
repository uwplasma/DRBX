"""Case-level stage ordering and public entry points."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
from importlib.metadata import version
import json
import fcntl
import os
from pathlib import Path
import pickle
import subprocess
import sys
from typing import TYPE_CHECKING

from ._receipts import read_json

if TYPE_CHECKING:
    from ..geometry_build import GeometryOptions
    from ..operator_build.perp import PerpendicularBuildOptions
    from ..operator_build.parallel import ParallelBuildOptions
    from ..options import MetricOptions, PolygonBuildOptions, RuntimeOptions


@dataclass(frozen=True)
class CaseOptions:
    metric: "MetricOptions"
    polygon: "PolygonBuildOptions"
    geometry: "GeometryOptions"
    parallel: "ParallelBuildOptions"
    perpendicular: "PerpendicularBuildOptions"
    runtime: "RuntimeOptions"
    owners: int = 1
    stage_threads: int = 2
    memory_budget_bytes: int | None = None
    build_devices: int = 1

    def __post_init__(self):
        if type(self.build_devices) is not int or self.build_devices < 1:
            raise ValueError("build_devices must be a positive integer")
        if self.memory_budget_bytes is not None and (type(self.memory_budget_bytes) is not int or self.memory_budget_bytes <= 0):
            raise ValueError("memory_budget_bytes must be a positive integer")
        n = self.geometry.resolution
        e = self.geometry.planes
        spec = self.metric.field_filter
        if spec is None or self.metric.vessel_path is None:
            raise ValueError("Nodal builds require the vessel and a filtered field")
        layout = (n, self.geometry.symmetry, self.geometry.field_periods)
        for option in (self.polygon, self.parallel, self.perpendicular):
            if (option.resolution, option.symmetry, option.field_periods) != layout:
                raise ValueError("Stage resolution, symmetry and physical periods must agree")
        if (self.polygon.planes, self.parallel.eta_planes, self.perpendicular.n_eta) != (e, e, e):
            raise ValueError("Stage plane counts must agree")
        parts = self.owner_parts
        if type(parts) is not int or parts < 1:
            raise ValueError("owners must be a positive integer")
        if type(self.stage_threads) is not int or self.stage_threads < 1:
            raise ValueError("stage_threads must be a positive integer")
        if self.parallel.owners not in (None, parts):
            raise ValueError("q.owners must match owners when specified")
        if self.runtime.owner_count not in (1, parts):
            raise ValueError("Runtime owner_count must be 1 or match owners")
        if self.runtime.cpu_device_count not in (1, parts):
            raise ValueError("Runtime cpu_device_count must be 1 or match owners")
        if e // parts < 4:
            raise ValueError("Owner export requires at least four eta planes per owner")
        if any(value != spec for value in (
            self.polygon.field_filter,
            self.geometry.field_filter, self.parallel.filter_spec, self.perpendicular.eta_filter,
        )):
            raise ValueError("Pass one filter specification to every consumer")
        if (
            self.geometry.polygon_rings, self.geometry.angular_subdivisions, self.geometry.bisections
        ) != (self.polygon.rings, self.polygon.disk_angles // n, self.polygon.bisections):
            raise ValueError("Use GeometryOptions.for_polygon for the production polygon route")
        if any(actual not in (None, expected) for actual, expected in zip(
            (self.runtime.resolution, self.runtime.symmetry, self.runtime.field_periods), layout, strict=True,
        )):
            raise ValueError("Runtime options disagree with the build layout")
        if (self.metric.makegrid_currents != self.perpendicular.makegrid_currents
                or self.metric.bfield_toroidal != self.perpendicular.bfield_toroidal
                or self.metric.table_grid != self.perpendicular.table_grid):
            raise ValueError("Metric/table and P must use the same MAKEGRID, currents, interpolation and table grid")


    @property
    def owner_parts(self) -> int:
        return self.owners


@contextmanager
def _case_lock(case):
    case.mkdir(parents=True, exist_ok=True)
    lock = os.open(case, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
    finally:
        os.close(lock)


def _settings(name, *, device, stage_threads=2, host_cpu_devices=1):
    threads = str(stage_threads)
    jaxlib = tuple(map(int, version("jaxlib").split(".")[:2]))
    settings = {
        **{key: threads for key in ("NPROC", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                  "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                                  "TF_NUM_INTRAOP_THREADS")},
        "TF_NUM_INTEROP_THREADS": "1",
        "JAX_PLATFORMS": "cpu",
        "JAX_ENABLE_X64": "true",
        "CUDA_VISIBLE_DEVICES": "",
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={host_cpu_devices}",
    }
    if name in ("mms_run", "physical_run") and device == "gpu":
        # cuSPARSE products replace the scatter-add lowering of the owner CSR products.
        settings.update(JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
                        JAX_BCOO_CUSPARSE_LOWERING="true")
        settings.pop("CUDA_VISIBLE_DEVICES")
        # Capture eligible PCG loops without overriding explicit compiler policy.
        if (host_cpu_devices == 1 and jaxlib >= (0, 12)
                and "xla_gpu_enable_command_buffer" not in os.environ.get("XLA_FLAGS", "")):
            settings["XLA_FLAGS"] += " --xla_gpu_enable_command_buffer=+WHILE"
    if name in ("mms_run", "physical_run"):
        settings["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {settings['XLA_FLAGS']}".lstrip()
    # Both workers inherit the parent process cache policy on supported runtimes.
    if jaxlib < (0, 10):
        settings.update(JAX_ENABLE_COMPILATION_CACHE="false", DRBX_DISABLE_COMPILATION_CACHE="1")
    return settings


def _execute(name, options, out, inputs, settings):
    env = {**os.environ, **settings}
    env.pop("DRBX_HOST_DEVICE_COUNT", None)
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb") as reply:
        try:
            child = subprocess.Popen([sys.executable, "-B", "-m", f"{__package__}._worker",
                                      name, str(out), str(writer)], stdin=subprocess.PIPE,
                                     pass_fds=(writer,), env=env)
        finally:
            os.close(writer)
        with child:
            try:
                with child.stdin:
                    pickle.dump((options, inputs), child.stdin)
                value = pickle.load(reply)
            except (EOFError, BrokenPipeError):
                raise ValueError(f"Stage {name} failed with exit status {child.wait()}; its error is above") from None
            if child.wait():
                raise ValueError(f"Stage {name} failed with exit status {child.returncode}; its error is above")
    return value


def _flow():
    from importlib.resources import files

    flow = files(f"{__package__.rsplit('.', 1)[0]}.mms").joinpath("manufactured_ion_flow_fit.json")
    return Path(str(flow))


def build_case(options: CaseOptions, case_dir):
    """Build with one coordinating process and publish one case.nc."""
    directory = Path(case_dir).resolve()
    with _case_lock(directory):
        settings = _settings("build", device="cpu", stage_threads=options.stage_threads,
                             host_cpu_devices=options.build_devices)
        settings["JAX_NUM_CPU_DEVICES"] = str(options.build_devices)
        return _execute("build", options, directory, {}, settings)


def run_mms(case_dir, mms_options, *, stage_threads=2, build_options=None, reference=None):
    """Load the built operators and construct the requested manufactured reference."""
    from functools import partial
    from ._rank_launch import scheduler_options
    from .storage import CaseReader
    from ..mms.restart import segment_controls
    from ..options import validate_dt_scale, validate_face_record_chunk, validate_mms_device

    directory = Path(case_dir).resolve()
    options = dict(mms_options)
    launch = options.get("launch_mode", "local")
    device = options.get("device", "cpu")
    device_selection = options.pop("device_selection", None)
    if launch not in ("local", "per_owner", "scheduler"):
        raise ValueError("Invalid MMS launch mode")
    validate_mms_device(device, launch)
    validate_face_record_chunk(options.get("face_record_chunk"))
    validate_dt_scale(options.setdefault("dt_scale", 1.0))
    options["dt_scale"] = float(options["dt_scale"])
    if type(stage_threads) is not int or stage_threads < 1:
        raise ValueError("stage_threads must be a positive integer")
    scheduler_options(options, owners=True)
    if launch == "local" and any(options.get(k) is not None for k in ("rank_rss_limit_bytes","run_timeout_seconds")):
        raise ValueError("Owner rank RSS and timeout options require launch_mode=per_owner")
    controls = segment_controls(options)
    options["runtime"].check_manufactured()
    with _case_lock(directory):
        case = directory/"case.nc"
        if not case.is_file():
            raise ValueError(f"No published case at {directory}. Run drbx build with this deck first.")
        with CaseReader(case) as reader:
            if build_options is not None:
                from .pipeline import settings

                if reader.metadata["scientific_settings"] != settings(build_options):
                    raise ValueError("Built case scientific settings differ from the deck")
            parts = reader.metadata["owners"]
            case_id = reader.case_id
        runtime = options["runtime"]
        if runtime.owner_count not in (1, parts) or runtime.cpu_device_count not in (1, parts):
            raise ValueError("Requested runtime owner layout differs from the built case")
        if controls and (parts != 1 or launch != "local"):
            raise ValueError("MMS checkpoint controls require one local owner")
        if reference is None:
            if build_options is None:
                raise ValueError("MMS preparation requires the case deck's original device inputs")
            from .reference import mms_reference

            reference = partial(mms_reference, build_options, directory)
        inputs = dict(case=case, case_id=case_id, mms_reference=reference, device_selection=device_selection)
        options["runtime"] = replace(runtime, owner_count=parts, cpu_device_count=parts)
        scientific = {k:v for k,v in options.items() if k not in controls}
        scientific["runtime"] = asdict(options["runtime"])
        # Keep independent laws/profiles and incompatible runs in separate output directories.
        signature = hashlib.sha256(json.dumps([case_id, scientific],sort_keys=True).encode()).hexdigest()[:20]
        run_dir = directory/"mms_run"/signature
        run_dir.mkdir(parents=True, exist_ok=True)
        env = _settings("mms_run", stage_threads=stage_threads, host_cpu_devices=parts if launch=="local" else 1,
                        device=device)
        if launch != "local":
            from ._rank_launch import launch_rank_run

            out = run_dir
            products, _ = launch_rank_run(options, out, inputs, env)
            return dict(owner_state=products["owner_state"], **read_json(products["summary"]))
        if parts == 1:
            options["checkpoint"] = dict(controls=controls, options=scientific, case_id=case_id)
        return _execute("mms_run", options, run_dir, inputs, env)


def run_physical(case_dir, physical_options, *, stage_threads=2):
    """Advance a seeded initial state on a built case with the local launch."""
    from ..options import validate_mms_device
    from .storage import CaseReader

    directory = Path(case_dir).resolve()
    options = dict(physical_options)
    device = options.get("device", "cpu")
    validate_mms_device(device, "local")
    if type(stage_threads) is not int or stage_threads < 1:
        raise ValueError("stage_threads must be a positive integer")
    with _case_lock(directory):
        with CaseReader(directory/"case.nc") as reader:
            parts, case_id = reader.metadata["owners"], reader.case_id
        runtime = options["runtime"]
        if runtime.owner_count not in (1, parts) or runtime.cpu_device_count not in (1, parts):
            raise ValueError("Requested runtime owner layout differs from the built case")
        if device == "gpu" and parts != 1:
            raise ValueError("[physical] GPU runs require exactly one owner")
        options["runtime"] = replace(runtime, owner_count=parts, cpu_device_count=parts)
        scientific = dict(options, runtime=asdict(options["runtime"]))
        signature = hashlib.sha256(json.dumps([case_id, scientific], sort_keys=True, default=str).encode()).hexdigest()[:20]
        run_dir = directory/"physical_run"/signature
        run_dir.mkdir(parents=True, exist_ok=True)
        env = _settings("physical_run", stage_threads=stage_threads, host_cpu_devices=parts, device=device)
        return _execute("physical_run", options, run_dir, dict(case=directory/"case.nc", case_id=case_id), env)
