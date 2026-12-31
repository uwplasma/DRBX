from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import re
import shlex
import stat
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from platformdirs import user_cache_dir

from ..config.boutinp import BoutConfig

_CACHE_MAX_GB = 2.0
_VALID_PRECISIONS = {"float32", "float64"}
_HOST_DEVICE_FLAG_PREFIX = "--xla_force_host_platform_device_count="
def initialize_distributed_runtime() -> tuple[int, int]:
    """Join the tasks of an ``srun`` or ``mpirun`` step when ``DRBX_DISTRIBUTED=1``.

    Returns ``(rank, world_size)``, ``(0, 1)`` on one process. Call it before
    any JAX computation. Without it a step of N tasks runs N independent
    copies. With it, a model that steps on one device per task (the four-field
    turbulence driver) still computes N identical copies and the first task
    writes the outputs. A plain ``python`` in a batch script is one task
    whatever ``SLURM_NTASKS`` says.
    """
    import jax

    env = os.environ
    tasks, local, launcher = _launcher(env)
    wanted = env.get("DRBX_DISTRIBUTED", "").strip().lower() in {"1", "true", "yes", "on"}
    if wanted and tasks > 1 and not jax.distributed.is_initialized():
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
        jax.distributed.initialize(local_device_ids=_local_gpu_ids(env, local, launcher, cuda=_cuda_requested(jax)),
                                   cluster_detection_method=launcher)
    return int(jax.process_index()), int(jax.process_count())


def _launcher(env) -> tuple[int, str, str | None]:
    """``(tasks, local rank, launcher)`` of this step, all from one launcher.

    ``mpirun`` (Open MPI) wins over Slurm, so an ``mpirun`` inside a batch
    script does not read the batch step's one-task Slurm variables.
    """

    if env.get("OMPI_COMM_WORLD_SIZE", "").isdecimal():
        return int(env["OMPI_COMM_WORLD_SIZE"]), env.get("OMPI_COMM_WORLD_LOCAL_RANK", ""), "ompi"
    if env.get("SLURM_STEP_NUM_TASKS", "").isdecimal():
        return int(env["SLURM_STEP_NUM_TASKS"]), env.get("SLURM_LOCALID", ""), "slurm"
    return 1, "", None


def _local_gpu_ids(env, local: str, launcher: str | None, *, cuda: bool) -> list[int] | None:
    """GPUs of this task, as indices into its ``CUDA_VISIBLE_DEVICES``; ``None`` leaves JAX's choice.

    ``cuda`` says whether JAX will start a CUDA backend. Each task takes G GPUs,
    G from ``_slurm_gpus_per_task`` under Slurm and 1 otherwise. A task that
    sees exactly its G GPUs (``srun --gpus-per-task``) takes them all; a single
    visible GPU is taken by every task that sees it. When the tasks of a node
    share more GPUs, local task ``i`` takes GPUs ``i G`` to ``i G + G - 1``,
    and a task past the last group raises here instead of failing later in
    the JAX coordination service. ``JAX_LOCAL_DEVICE_IDS`` overrides all of this.
    """

    visible = [v for v in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip() not in ("", "-1", "NoDevFiles")]
    if not cuda or not visible or not local.isdecimal() or env.get("JAX_LOCAL_DEVICE_IDS"):
        return None
    group = _slurm_gpus_per_task(env) if launcher == "slurm" else 1
    if len(visible) in (1, group):
        return list(range(len(visible)))
    start = int(local) * group
    if start + group > len(visible):
        raise RuntimeError(
            f"task {local} of this node has no GPU of its own: CUDA_VISIBLE_DEVICES lists {len(visible)} "
            f"and each task takes {group}. Run at most {len(visible) // group} tasks per node, give each task "
            "its GPUs (srun --gpus-per-task), or set JAX_LOCAL_DEVICE_IDS to share them."
        )
    return list(range(start, start + group))


def _slurm_gpus_per_task(env) -> int:
    """GPUs per task of a Slurm step, from ``SLURM_TRES_PER_TASK``, else ``SLURM_GPUS_PER_TASK``.

    The TRES form is the step's resolved request and wins over a
    ``SLURM_GPUS_PER_TASK`` inherited from the allocation. It lists
    ``cpu:4,gres/gpu:2`` or ``gres/gpu=2``; a typed request adds the type,
    ``gres/gpu:a100:2``, and a request naming several types gives the sum of
    their counts. Returns 1 when neither gives a positive count.
    """

    counts = []
    for entry in env.get("SLURM_TRES_PER_TASK", "").split(","):
        fields = entry.replace("=", ":").split(":")
        if fields[0] in ("gres/gpu", "gpu") and len(fields) > 1 and fields[-1].isdecimal():
            counts.append(int(fields[-1]))
    inherited = env.get("SLURM_GPUS_PER_TASK", "")
    count = sum(counts) if counts else (int(inherited) if inherited.isdecimal() else 0)
    return count if count > 0 else 1


def _cuda_requested(jax) -> bool:
    """Whether JAX will start a CUDA backend: allowed by the platform setting and a CUDA plugin installed."""

    import importlib.util

    platforms = str(jax.config.jax_platforms or os.environ.get("JAX_PLATFORM_NAME") or "")
    if platforms and not any(name in platforms for name in ("cuda", "gpu")):
        return False
    return any(importlib.util.find_spec(name) is not None for name in ("jax_cuda12_plugin", "jax_cuda13_plugin"))


def resolve_runtime_precision(
    *,
    requested: str | None = None,
    config: BoutConfig | None = None,
) -> str:
    candidate = requested
    if candidate is None and config is not None and config.has_option("runtime", "precision"):
        parsed = config.parsed("runtime", "precision")
        candidate = str(parsed)
    if candidate is None:
        candidate = os.environ.get("DRBX_PRECISION", "float64")
    normalized = str(candidate).strip().lower()
    if normalized not in _VALID_PRECISIONS:
        raise ValueError(f"Unsupported precision {candidate!r}; expected one of {sorted(_VALID_PRECISIONS)}")
    return normalized


def resolve_host_device_count(*, requested: int | str | None = None) -> int | None:
    candidate = requested
    if candidate is None:
        candidate = os.environ.get("DRBX_HOST_DEVICE_COUNT")
    if candidate is None:
        return None
    normalized = str(candidate).strip()
    if not normalized or normalized == "0":
        return None
    try:
        value = int(normalized)
    except ValueError as exc:
        raise ValueError(f"Unsupported host device count {candidate!r}; expected a positive integer") from exc
    if value <= 0:
        raise ValueError(f"Unsupported host device count {candidate!r}; expected a positive integer")
    return value


def configure_jax_runtime(
    *,
    precision: str | None = None,
    host_device_count: int | str | None = None,
) -> Path | None:
    resolved_precision = resolve_runtime_precision(requested=precision)
    os.environ["DRBX_PRECISION"] = resolved_precision
    resolved_host_device_count = resolve_host_device_count(requested=host_device_count)
    if resolved_host_device_count is not None:
        os.environ["DRBX_HOST_DEVICE_COUNT"] = str(resolved_host_device_count)
        _configure_host_device_count_xla_flags(resolved_host_device_count)
    import jax
    import solvax  # noqa: F401  Install CPU hang guards before geometry or linear analysis can trace.

    jax.config.update("jax_enable_x64", resolved_precision == "float64")
    if os.environ.get("DRBX_DISABLE_COMPILATION_CACHE", "").strip().lower() in {"1", "true", "yes", "on"}:
        jax.config.update("jax_enable_compilation_cache", False)
    if not jax.config.jax_enable_compilation_cache:
        return None
    # Respect a preconfigured JAX cache, including a remote storage backend.
    current = jax.config.jax_compilation_cache_dir
    if current and not os.environ.get("DRBX_CACHE_DIR"):
        return None if "://" in str(current) else Path(current)

    cache_dir = _compilation_cache_dir()
    if cache_dir is None:
        return None
    _prune_compilation_cache(cache_dir)
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    for setting, cast in (("persistent_cache_min_compile_time_secs", float),
                          ("persistent_cache_min_entry_size_bytes", int)):
        value = os.environ.get("DRBX_" + setting.upper())
        if value is not None or "JAX_" + setting.upper() not in os.environ:
            jax.config.update("jax_" + setting, cast(value or 0))
    return cache_dir


def runtime_numpy_dtype(*, precision: str | None = None) -> Any:
    import numpy as np

    resolved = resolve_runtime_precision(requested=precision)
    return np.float32 if resolved == "float32" else np.float64


def runtime_jax_dtype(*, precision: str | None = None) -> Any:
    import jax.numpy as jnp

    resolved = resolve_runtime_precision(requested=precision)
    return jnp.float32 if resolved == "float32" else jnp.float64


def runtime_parallel_summary() -> dict[str, Any]:
    import jax

    requested_host_devices = resolve_host_device_count()
    xla_flags = os.environ.get("XLA_FLAGS", "")
    configured_host_devices = _extract_host_device_count_from_flags(xla_flags)
    return {
        "backend": jax.default_backend(),
        "cpu_count": os.cpu_count(),
        "device_count": jax.device_count(),
        "local_device_count": jax.local_device_count(),
        "devices": [str(device) for device in jax.devices()],
        "requested_host_device_count": requested_host_devices,
        "configured_host_device_count": configured_host_devices,
        "explicit_host_device_parallelism_enabled": (
            jax.default_backend() == "cpu" and jax.local_device_count() > 1
        ),
        "xla_flags": xla_flags,
    }


def _cache_cpu_count() -> int:
    """CPU executables can retain the parallelism of the compiling process."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError, NotImplementedError):
        return getattr(os, "process_cpu_count", os.cpu_count)() or 1


def _compilation_cache_dir() -> Path | None:
    """Prefer explicit paths, then private scratch, then the OS user cache."""
    override = os.environ.get("DRBX_CACHE_DIR")
    xdg = os.environ.get("XDG_CACHE_HOME")
    if not override and not xdg and os.name == "posix":
        for name in ("SCRATCH", "PSCRATCH"):
            root = Path(os.environ.get(name, ""))
            try:
                if root.is_absolute() and _trusted_directory(root, private=True):
                    cache = root / f".drbx-jax-cache-cpu{_cache_cpu_count()}"
                    cache.mkdir(mode=0o700, exist_ok=True)
                    if _trusted_directory(cache, private=True):
                        return cache
            except OSError:
                continue
    try:
        if override:
            cache = Path(override).expanduser()
        else:
            base = Path(xdg).expanduser() / "drbx" if xdg else Path(user_cache_dir("drbx", appauthor=False))
            base.mkdir(mode=0o700, parents=True, exist_ok=True)
            if os.name == "posix" and not _trusted_directory(base):
                return None
            cache = base / f"jax_compilation_cache-cpu{_cache_cpu_count()}"
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not override and os.name == "posix":
            return cache if _trusted_directory(cache) else None
        if os.access(cache, os.W_OK | os.X_OK):
            return cache
    except (OSError, RuntimeError):
        pass  # A read-only filesystem or unavailable home must not prevent a solve.
    return None


@functools.lru_cache  # Warn once per value.
def _cache_limit_bytes(value: str | None) -> float:
    try:
        limit = float(value or _CACHE_MAX_GB)
    except ValueError:
        limit = -1.0
    if not (math.isfinite(limit) and limit >= 0):
        logging.getLogger(__name__).warning(
            "DRBX_CACHE_MAX_GB=%r is not a number of zero or more, using %g", value, _CACHE_MAX_GB)
        limit = _CACHE_MAX_GB
    return limit * 1e9


def _real_entries(directory: Path, pattern: str, *, folders: bool) -> Iterator[os.DirEntry]:
    """Matching files or folders of a directory, without symlinks and unreadable entries."""
    try:
        for entry in os.scandir(directory):
            if re.fullmatch(pattern, entry.name):
                if entry.is_dir(follow_symlinks=False) if folders else entry.is_file(follow_symlinks=False):
                    yield entry
    except OSError:
        pass


def _prune_compilation_cache(cache_dir: Path) -> None:
    """Delete the least recently used entries of the default cache above the limit, once a day.

    A folder chosen with ``DRBX_CACHE_DIR`` may hold files of others and is left
    alone. JAX's own ``jax_compilation_cache_max_size`` rescans the directory at
    every write, needs ``filelock`` and, before JAX 0.11.2, fails on entries it
    wrote without a limit.
    """
    limit = _cache_limit_bytes(os.environ.get("DRBX_CACHE_MAX_GB"))
    if limit == 0 or os.environ.get("DRBX_CACHE_DIR"):
        return
    stamp = cache_dir / ".pruned"
    try:
        if stamp.exists() and time.time() - stamp.stat().st_mtime < 86400:
            return
        stamp.touch()
        root = cache_dir.parent.resolve()
    except (OSError, RuntimeError):
        return
    entries = []
    # The default location holds one folder per CPU count: count them together.
    # Earlier versions wrote to jax_compilation_cache without a count.
    stem = cache_dir.name.split("-cpu")[0]
    count = "(-cpu[1-9][0-9]*)" + ("?" if stem == "jax_compilation_cache" else "")
    for folder in _real_entries(root, re.escape(stem) + count, folders=True):
        for entry in _real_entries(Path(folder.path), ".*-cache", folders=False):
            with contextlib.suppress(OSError):
                info = entry.stat(follow_symlinks=False)
                size = info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
                entries.append((max(info.st_atime, info.st_mtime), size, entry.path))
    excess = sum(size for _, size, _ in entries) - limit
    for _, size, path in sorted(entries):
        if excess <= 0:
            break
        with contextlib.suppress(OSError, RuntimeError):
            if root in Path(path).resolve().parents:
                Path(path).unlink(missing_ok=True)  # Another process may have deleted it.
                excess -= size


def _trusted_directory(path: Path, *, private: bool = False) -> bool:
    info = path.lstat()
    return (
        stat.S_ISDIR(info.st_mode)
        and (stat.S_IMODE(info.st_mode) == 0o700 if private else not info.st_mode & 0o022)
        and info.st_uid == os.getuid()
        and os.access(path, os.R_OK | os.W_OK | os.X_OK)
    )


def _configure_host_device_count_xla_flags(host_device_count: int) -> None:
    existing_flags = os.environ.get("XLA_FLAGS", "")
    configured_count = _extract_host_device_count_from_flags(existing_flags)
    if configured_count == host_device_count:
        return
    if "jax" in sys.modules:
        raise RuntimeError(
            "DRBX_HOST_DEVICE_COUNT must be set before importing jax/drbx so CPU devices can be configured."
        )
    tokens = [token for token in shlex.split(existing_flags) if not token.startswith(_HOST_DEVICE_FLAG_PREFIX)]
    tokens.append(f"{_HOST_DEVICE_FLAG_PREFIX}{host_device_count}")
    os.environ["XLA_FLAGS"] = " ".join(tokens)


def _extract_host_device_count_from_flags(flags: str) -> int | None:
    for token in shlex.split(flags):
        if token.startswith(_HOST_DEVICE_FLAG_PREFIX):
            try:
                return int(token.split("=", 1)[1])
            except ValueError:
                return None
    return None
