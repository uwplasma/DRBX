"""Select deck routes using measured MMS timings."""

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform


def cpu_model():
    """Identify the CPU model without including the machine name."""
    system, architecture = platform.system(), platform.machine()
    if system == "Linux":
        cpuinfo_path = Path("/proc/cpuinfo")
        if cpuinfo_path.is_file():
            with cpuinfo_path.open() as cpuinfo:
                for line in cpuinfo:
                    if line.startswith("model name"):
                        return line.partition(":")[2].strip()
    if system == "Darwin":
        import subprocess

        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return f"{system} {architecture}"


def _positive_number(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def _pick(profile, run, mms, geometry, field, *, checkpointed):
    from ._hashing import sha256_file
    from .case.case import _local_gpu_models

    if not isinstance(profile, Mapping) or not isinstance(profile.get("runs"), list):
        raise ValueError("The MMS placement profile must contain a runs list")
    if profile.get("jax_version") != version("jax") or profile.get("cpu_model") != cpu_model():
        return None
    if profile.get("sources") != {name: sha256_file(path) for name, path in (
        ("makegrid", geometry.makegrid_path), ("vessel", geometry.vessel_path),
    )}:
        return None

    workload = {key: getattr(mms, key) for key in (
        "field_profile", "wall_law", "capture_static_rhs", "face_record_chunk", "ampere_rtol",
    )}
    workload.update(resolution=run.resolution, threads=run.threads, symmetry=run.symmetry,
                    field_periods=run.field_periods, geometry_resolution=list(geometry.resolution),
                    rings=geometry.rings, currents=list(geometry.makegrid_currents),
                    max_harmonic_per_period=field.max_harmonic_per_period,
                    samples_per_period=field.samples_per_period, table_grid=list(field.table_grid),
                    filter_map=field.filter_map, stop_after_first=mms.stop_after_first)

    @cache
    def local_gpu_models():
        return _local_gpu_models(run.threads)

    memory_fraction = os.environ.get("XLA_CLIENT_MEM_FRACTION") or os.environ.get(
        "XLA_PYTHON_CLIENT_MEM_FRACTION", ""
    )
    gpu_memory = (
        ("gpu_allocator", "default", os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default").lower()),
        ("gpu_unified_memory", "0", os.environ.get("TF_FORCE_UNIFIED_MEMORY", "0")),
        ("gpu_memory_fraction", "", memory_fraction),
    )
    eligible = []
    for row in profile["runs"]:
        if not isinstance(row, Mapping) or any(row.get(key) != value for key, value in workload.items()):
            continue
        owners, steps = row.get("owners"), row.get("steps")
        device, launch = row.get("device"), row.get("launch_mode")
        preconditioner = row.get("ampere_preconditioner")
        if (type(owners) is not int or not 1 <= owners <= run.resolution // 4
                or type(steps) is not int or steps < 2
                or device not in ("cpu", "gpu") or launch not in ("local", "per_owner", "scheduler")
                or preconditioner not in ("shifted", "plane")):
            continue
        explicit = (run.owners, mms.device, mms.launch_mode, mms.ampere_preconditioner)
        if any(request not in ("auto", choice) for request, choice in
               zip(explicit, (owners, device, launch, preconditioner), strict=True)):
            continue
        if checkpointed and (owners != 1 or launch != "local"):
            continue
        if launch != "scheduler" and mms.launch_mode != "auto" and mms.rank_command is not None:
            continue
        if launch == "local" and (mms.rank_rss_limit_bytes or mms.run_timeout_seconds):
            continue
        if launch == "scheduler" and (not mms.rank_command
                or (run.owners == "auto" and "{owners}" not in mms.rank_command)
                or row.get("nodes") != int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))):
            continue
        difference = row.get("maximum_relative_state_difference")
        first, warm, setup = (row.get(key) for key in (
            "first_step_seconds", "warm_step_seconds", "setup_seconds",
        ))
        if (not all(_positive_number(value) for value in (first, warm, setup))
                or type(difference) not in (int, float) or not 0 <= difference <= 1e-10):
            continue
        elapsed = setup + first + (mms.max_steps - 1) * warm if mms.max_steps is not None else warm
        models = row.get("gpu_models", ())
        if not isinstance(models, (list, tuple)) or any(not isinstance(model, str) for model in models):
            continue
        if device == "gpu" and any(row.get(key, default) != actual for key, default, actual in gpu_memory):
            continue
        eligible.append((elapsed, setup + first, owners, device, launch, preconditioner, tuple(models)))

    duration = "estimated run time" if mms.max_steps is not None else "warm step"
    for elapsed, _, owners, device, launch, preconditioner, models in sorted(eligible):
        if device == "gpu":
            local_owners = owners
            if launch == "scheduler":
                per_node = os.environ.get("SLURM_GPUS_ON_NODE", "")
                nodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "1"))
                if not per_node.isdecimal() or int(per_node) * nodes != owners:
                    continue
                local_owners = int(per_node)
            if len(models) != local_owners or models != local_gpu_models()[:local_owners]:
                continue
        print(f"MMS measured route: {device}, {launch}, {owners} owner(s), "
              f"Ampère {preconditioner}, {duration} {elapsed:.3f} s. "
              'Override with mms.device = "cpu" or "gpu".', flush=True)
        return owners, device, launch, preconditioner
    return None


def resolve_placement(config, *, published_owners=None):
    """Resolve automatic deck fields and preserve an existing case layout."""
    from .mms.restart import segment_controls

    run, mms = config["fci_nodal"], config["mms"]
    if run.owners == "auto" and published_owners is not None:
        run = replace(run, owners=published_owners)
    selected = None
    if mms.placement_profile and "auto" in (
        run.owners, mms.device, mms.launch_mode, mms.ampere_preconditioner,
    ):
        print("MMS placement: checking measured routes", flush=True)
        selected = _pick(json.loads(mms.placement_profile.read_text()), run, mms,
                         config["geometry"], config["field_filter"],
                         checkpointed=bool(segment_controls(vars(mms))))
        if selected is None:
            print("MMS placement: no matching measured route. Using default placement.", flush=True)
    if selected is None:
        launch = mms.launch_mode
        if launch == "auto":
            launch = "scheduler" if mms.rank_command is not None else "local"
        selected = (1 if run.owners == "auto" else run.owners, mms.device, launch,
                    "shifted" if mms.ampere_preconditioner == "auto" else mms.ampere_preconditioner)
    owners, device, launch, preconditioner = selected
    rank_settings = {}
    if launch == "scheduler" and mms.rank_command is not None:
        rank_settings["rank_command"] = tuple(str(owners) if arg == "{owners}" else arg
                                              for arg in mms.rank_command)
    elif mms.launch_mode == "auto":
        rank_settings.update(rank_command=None, rank_index_env=None, collectives_interface=None)
    return {**config, "fci_nodal": replace(run, owners=owners),
            "mms": replace(mms, device=device, launch_mode=launch, ampere_preconditioner=preconditioner,
                           **rank_settings)}
