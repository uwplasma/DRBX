from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from drbx.runtime import resolve_host_device_count


def test_resolve_host_device_count_defaults_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DRBX_HOST_DEVICE_COUNT", raising=False)

    assert resolve_host_device_count() is None


def test_resolve_host_device_count_validates_positive_integer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DRBX_HOST_DEVICE_COUNT", "4")
    assert resolve_host_device_count() == 4

    monkeypatch.setenv("DRBX_HOST_DEVICE_COUNT", "0")
    assert resolve_host_device_count() is None

    monkeypatch.setenv("DRBX_HOST_DEVICE_COUNT", "-2")
    with pytest.raises(ValueError):
        resolve_host_device_count()

    monkeypatch.setenv("DRBX_HOST_DEVICE_COUNT", "abc")
    with pytest.raises(ValueError):
        resolve_host_device_count()


def test_runtime_parallel_summary_respects_host_device_count_in_fresh_process() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent(
        """
        import json
        from drbx.runtime import runtime_parallel_summary
        print(json.dumps(runtime_parallel_summary(), sort_keys=True))
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    env["DRBX_HOST_DEVICE_COUNT"] = "3"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["requested_host_device_count"] == 3
    assert payload["configured_host_device_count"] == 3
    assert payload["local_device_count"] == 3
    assert payload["explicit_host_device_parallelism_enabled"] is True


def test_precision_is_resolved_from_argument_then_config_then_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from drbx.config.boutinp import parse_bout_input
    from drbx.runtime.performance import resolve_runtime_precision, runtime_numpy_dtype

    monkeypatch.delenv("DRBX_PRECISION", raising=False)
    config = parse_bout_input("[runtime]\nprecision = float32\n")

    assert resolve_runtime_precision() == "float64"
    assert resolve_runtime_precision(config=config) == "float32"
    assert resolve_runtime_precision(requested=" FLOAT64 ", config=config) == "float64"
    monkeypatch.setenv("DRBX_PRECISION", "float32")
    assert resolve_runtime_precision() == "float32"
    assert runtime_numpy_dtype() is np.float32
    with pytest.raises(ValueError, match="Unsupported precision"):
        resolve_runtime_precision(requested="float16")


def test_host_device_flag_replaces_only_its_own_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from drbx.runtime import performance

    flag = performance._HOST_DEVICE_FLAG_PREFIX
    monkeypatch.setenv("XLA_FLAGS", f"--xla_a=1 {flag}2")
    performance._configure_host_device_count_xla_flags(2)  # already configured: no-op even after jax import
    assert os.environ["XLA_FLAGS"] == f"--xla_a=1 {flag}2"
    with pytest.raises(RuntimeError, match="before importing jax"):
        performance._configure_host_device_count_xla_flags(4)

    monkeypatch.delitem(sys.modules, "jax")  # restored by monkeypatch at teardown
    performance._configure_host_device_count_xla_flags(4)
    assert os.environ["XLA_FLAGS"] == f"--xla_a=1 {flag}4"
    assert performance._extract_host_device_count_from_flags(f"{flag}x") is None


def test_initialize_distributed_runtime_is_opt_in_for_a_parallel_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jax
    from drbx.runtime import initialize_distributed_runtime

    calls: list[object] = []
    monkeypatch.setattr(jax.distributed, "initialize",
                        lambda local_device_ids, cluster_detection_method: calls.append(local_device_ids))
    for name in ("DRBX_DISTRIBUTED", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "CUDA_VISIBLE_DEVICES",
                 "SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SLURM_NTASKS", "8")  # an allocation, not a step
    assert initialize_distributed_runtime() == (0, 1)
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "8")  # srun -n 8, not asked for
    assert initialize_distributed_runtime() == (0, 1)
    monkeypatch.setenv("DRBX_DISTRIBUTED", "1")
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "1")  # asked for, one task
    assert initialize_distributed_runtime() == (0, 1)
    assert calls == []
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "8")
    assert initialize_distributed_runtime() == (0, 1)
    assert calls == [None]


def _start(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> list[tuple[object, object]]:
    """Run ``initialize_distributed_runtime`` under ``env`` with a CUDA backend; return its initialize calls."""

    import jax
    from drbx.runtime import initialize_distributed_runtime

    calls: list[tuple[object, object]] = []
    monkeypatch.setattr(jax.distributed, "initialize",
                        lambda local_device_ids, cluster_detection_method: calls.append(
                            (local_device_ids, cluster_detection_method)))
    monkeypatch.setattr("drbx.runtime.performance._cuda_requested", lambda jax_module: True)
    for name in ("SLURM_STEP_NUM_TASKS", "SLURM_LOCALID", "SLURM_GPUS_PER_TASK", "SLURM_TRES_PER_TASK",
                 "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_LOCAL_RANK", "CUDA_VISIBLE_DEVICES", "JAX_LOCAL_DEVICE_IDS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in {"DRBX_DISTRIBUTED": "1", **env}.items():
        monkeypatch.setenv(name, value)
    initialize_distributed_runtime()
    return calls


SHARED = {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}  # srun --gpus-per-node 4: every task sees all four


def test_distributed_tasks_get_disjoint_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    slurm = {**SHARED, "SLURM_STEP_NUM_TASKS": "4"}
    assert [_start(monkeypatch, {**slurm, "SLURM_LOCALID": str(i)}) for i in range(4)] == [
        [([i], "slurm")] for i in range(4)]
    # Two tasks sharing four GPUs with two GPUs per task take disjoint pairs.
    pairs = {**SHARED, "SLURM_STEP_NUM_TASKS": "2", "SLURM_GPUS_PER_TASK": "2"}
    assert _start(monkeypatch, {**pairs, "SLURM_LOCALID": "0"}) == [([0, 1], "slurm")]
    assert _start(monkeypatch, {**pairs, "SLURM_LOCALID": "1"}) == [([2, 3], "slurm")]
    # Newer Slurm reports the request only in SLURM_TRES_PER_TASK, possibly with a GPU type.
    for tres in ("cpu:4,gres/gpu:2", "cpu=4,gres/gpu=2", "gres/gpu:a100:2,cpu:8"):
        tres_pairs = {**SHARED, "SLURM_STEP_NUM_TASKS": "2", "SLURM_TRES_PER_TASK": tres}
        assert _start(monkeypatch, {**tres_pairs, "SLURM_LOCALID": "1"}) == [([2, 3], "slurm")]
        assert _start(monkeypatch, {**tres_pairs, "SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "6,7"}) == [
            ([0, 1], "slurm")]
    # The step's TRES request wins over an inherited SLURM_GPUS_PER_TASK; several GPU types add up.
    for tres, inherited in (("cpu:4,gres/gpu:2", "1"), ("gres/gpu:a100:1,gres/gpu:a40:1", ""),
                            ("gres/gpu:a100:1,gres/gpu:a40:1", "1")):
        env = {**SHARED, "SLURM_STEP_NUM_TASKS": "2", "SLURM_TRES_PER_TASK": tres, "SLURM_LOCALID": "1"}
        if inherited:
            env["SLURM_GPUS_PER_TASK"] = inherited
        assert _start(monkeypatch, env) == [([2, 3], "slurm")]
    # srun --gpus-per-task: each task sees only its own GPUs, numbered from 0, and takes them all.
    own = {"SLURM_STEP_NUM_TASKS": "4", "SLURM_LOCALID": "2"}
    assert _start(monkeypatch, {**own, "CUDA_VISIBLE_DEVICES": "2", "SLURM_GPUS_PER_TASK": "1"}) == [([0], "slurm")]
    own_pair = {**own, "CUDA_VISIBLE_DEVICES": "4,5", "SLURM_GPUS_PER_TASK": "2"}
    assert _start(monkeypatch, own_pair) == [([0, 1], "slurm")]
    assert _start(monkeypatch, {**slurm, "SLURM_LOCALID": "1", "CUDA_VISIBLE_DEVICES": "GPU-a1,GPU-b2"}) == [
        ([1], "slurm")]
    for env in ({**slurm, "SLURM_LOCALID": "0", "CUDA_VISIBLE_DEVICES": "NoDevFiles"},
                {**slurm, "SLURM_LOCALID": "0", "JAX_LOCAL_DEVICE_IDS": "2"}):
        assert _start(monkeypatch, env) == [(None, "slurm")]


def test_distributed_task_without_gpus_fails_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="task 4 of this node has no GPU of its own"):
        _start(monkeypatch, {**SHARED, "SLURM_STEP_NUM_TASKS": "5", "SLURM_LOCALID": "4"})
    with pytest.raises(RuntimeError, match="task 2 of this node has no GPU of its own.*each task takes 2"):
        _start(monkeypatch, {**SHARED, "SLURM_STEP_NUM_TASKS": "3", "SLURM_GPUS_PER_TASK": "2", "SLURM_LOCALID": "2"})
    from drbx.runtime.performance import _local_gpu_ids

    assert _local_gpu_ids({**SHARED}, "5", "slurm", cuda=False) is None  # CPU-only run on a GPU node


def test_mpirun_inside_a_batch_step_uses_open_mpi_throughout(monkeypatch: pytest.MonkeyPatch) -> None:
    # The batch step is one Slurm task; mpirun started two ranks. Count, rank and detection all come from Open MPI.
    batch = {**SHARED, "SLURM_STEP_NUM_TASKS": "1", "SLURM_LOCALID": "0", "SLURM_GPUS_PER_TASK": "4"}
    ompi = {"OMPI_COMM_WORLD_SIZE": "2", "OMPI_COMM_WORLD_LOCAL_RANK": "1"}
    assert _start(monkeypatch, {**batch, **ompi}) == [([1], "ompi")]
    assert _start(monkeypatch, batch) == []  # one Slurm task, nothing to join


@pytest.fixture
def cache_paths(tmp_path, monkeypatch):
    from drbx.runtime import performance

    for key in ("DRBX_CACHE_DIR", "XDG_CACHE_HOME", "SCRATCH", "PSCRATCH", "SLURM_JOB_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(performance, "user_cache_dir", lambda *a, **kw: tmp_path / "os-cache")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {2, 3}, raising=False)
    return performance._compilation_cache_dir


def test_cache_defaults_and_overrides(cache_paths, tmp_path, monkeypatch):
    assert cache_paths().parent == tmp_path / "os-cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_paths() == tmp_path / "xdg/drbx/jax_compilation_cache-cpu2"
    override = tmp_path / "explicit"
    monkeypatch.setenv("DRBX_CACHE_DIR", str(override))
    assert cache_paths() == override
    override.rmdir()
    override.touch()
    assert cache_paths() is None


@pytest.mark.skipif(os.name != "posix", reason="Unix scratch permissions")
def test_scratch_selection_needs_no_scheduler(cache_paths, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    local = cache_paths()
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o700)
    monkeypatch.setenv("SCRATCH", str(scratch))
    cache = scratch / ".drbx-jax-cache-cpu2"
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda _: cache_paths(), range(8))) == [cache] * 8
    assert cache.stat().st_mode & 0o777 == 0o700
    scratch.chmod(0o777)
    assert cache_paths() == local
    monkeypatch.setenv("PSCRATCH", str(tmp_path))
    tmp_path.chmod(0o700)
    assert cache_paths() == tmp_path / ".drbx-jax-cache-cpu2"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache_paths() == tmp_path / "xdg/drbx/jax_compilation_cache-cpu2"


@pytest.mark.skipif(os.name != "posix", reason="Unix scratch permissions")
def test_unsafe_cache_is_skipped_without_modifying_it(cache_paths, tmp_path, monkeypatch):
    local = cache_paths()
    monkeypatch.setenv("SCRATCH", "relative")
    monkeypatch.setenv("PSCRATCH", str(tmp_path))
    tmp_path.chmod(0o700)
    cache = tmp_path / ".drbx-jax-cache-cpu2"
    cache.symlink_to(local)
    assert cache_paths() == local
    cache.unlink()
    cache.mkdir()
    cache.chmod(0o770)
    assert cache_paths() == local
    assert cache.stat().st_mode & 0o777 == 0o770
    local.chmod(0o770)
    assert cache_paths() is None
    local.chmod(0o700)
    local.parent.chmod(0o777)
    assert cache_paths() is None


@pytest.fixture
def prune(cache_paths, monkeypatch):
    """Prune the default cache with a limit in units of 4 KiB files, ignoring the daily stamp."""
    from drbx.runtime import performance

    def run(files):
        monkeypatch.setenv("DRBX_CACHE_MAX_GB", files if isinstance(files, str) else str(files * 4096e-9))
        cache = cache_paths()
        (cache / ".pruned").unlink(missing_ok=True)
        performance._prune_compilation_cache(cache)

    return run


def _cache_file(path, age=0):
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"x" * 4096)
    os.utime(path, (1e9 - age, 1e9 - age))
    return path


def test_cache_limit_deletes_the_least_recently_used_entries_once_a_day(cache_paths, prune):
    from drbx.runtime.performance import _prune_compilation_cache

    cache = cache_paths()
    new, used = _cache_file(cache / "new-cache"), _cache_file(cache / "used-cache", 1)
    stale = _cache_file(cache.parent / "jax_compilation_cache" / "stale-cache", 2)
    other = _cache_file(stale.with_name("keep.txt"), 3)
    prune(0)
    assert stale.exists()
    prune(2.5)
    assert not stale.exists() and other.exists() and used.exists() and new.exists()
    prune(1.5)
    assert not used.exists() and new.exists()
    old = _cache_file(cache / "old-cache", 9)
    _prune_compilation_cache(cache)
    assert old.exists()  # pruned less than a day ago


@pytest.mark.skipif(os.name != "posix", reason="Unix symlinks")
def test_cache_limit_never_follows_symlinks(cache_paths, prune, tmp_path):
    cache = cache_paths()
    outside = _cache_file(tmp_path / "elsewhere" / "outside-cache")
    (cache.parent / "jax_compilation_cache-cpu9").symlink_to(outside.parent)
    (cache / "link-cache").symlink_to(outside)
    prune(0.5)
    assert outside.exists() and (cache / "link-cache").is_symlink()


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "2GB"])
def test_invalid_cache_limit_warns_once_and_uses_the_default(prune, cache_paths, value, caplog):
    entry = _cache_file(cache_paths() / "kept-cache")
    prune(value)
    prune(value)
    assert entry.exists() and caplog.text.count("DRBX_CACHE_MAX_GB") == 1


@pytest.mark.skipif(os.name != "posix", reason="Unix symlinks")
def test_cache_limit_skips_entries_it_cannot_delete(cache_paths, prune):
    cache = cache_paths()
    entry = _cache_file(cache / "z-cache")
    (cache.parent / "jax_compilation_cache-cpu3").write_text("file")
    (cache.parent / "jax_compilation_cache-cpu4").symlink_to("missing")
    (cache / "a-cache").mkdir()
    (cache / "b-cache").symlink_to("missing")
    prune(0.5)
    assert not entry.exists() and (cache / "a-cache").is_dir()


@pytest.mark.skipif(not hasattr(os.stat_result, "st_blocks"), reason="no block count")
def test_cache_limit_counts_disk_blocks(cache_paths, prune):
    small = [cache_paths() / f"{i}-cache" for i in range(20)]
    for path in small:
        path.write_bytes(b"x")
    if small[0].stat().st_blocks == 0:
        pytest.skip("the filesystem stores small files inline")
    prune(0.5)
    assert sum(path.exists() for path in small) < 20


@pytest.mark.parametrize("location", ["user", "scratch"])
def test_cache_limit_only_prunes_folders_drbx_creates(cache_paths, prune, tmp_path, monkeypatch, location):
    if location == "scratch":
        if os.name != "posix":
            pytest.skip("Unix scratch permissions")
        tmp_path.chmod(0o700)
        monkeypatch.setenv("SCRATCH", str(tmp_path))
    root, stem = cache_paths().parent, cache_paths().name.removesuffix("-cpu2")
    names = ["jax_compilation_cache-backup", ".drbx-jax-cache-other", ".drbx-jax-cache", f"{stem}-cpu", f"{stem}-cpu0", f"{stem}-cpu2-old"]
    if location == "scratch":
        names.append("jax_compilation_cache")
    foreign = [_cache_file(root / name / "old-cache", 9) for name in names]
    own = _cache_file(root / f"{stem}-cpu16" / "old-cache", 1)
    prune(0.5)
    assert all(path.exists() for path in foreign) and not own.exists()


def test_cache_limit_counts_files_deleted_by_another_process(cache_paths, prune, monkeypatch):
    cache = cache_paths()
    new, old = _cache_file(cache / "new-cache"), _cache_file(cache / "old-cache", 1)
    unlink = Path.unlink

    def vanish_first(path, missing_ok=False):
        if path.name == "old-cache":
            os.unlink(path)
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", vanish_first)
    prune(1.5)
    assert new.exists() and not old.exists()


def test_cache_limit_leaves_a_chosen_directory_alone(cache_paths, prune, tmp_path, monkeypatch):
    monkeypatch.setenv("DRBX_CACHE_DIR", str(tmp_path / "chosen"))
    entry = _cache_file(cache_paths() / "mine-cache")
    prune(0.5)
    assert entry.exists()


def test_existing_jax_cache_is_respected(cache_paths, tmp_path, monkeypatch):
    monkeypatch.delenv("DRBX_DISABLE_COMPILATION_CACHE", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))
    env = dict(os.environ, JAX_COMPILATION_CACHE_DIR=str(tmp_path), JAX_ENABLE_COMPILATION_CACHE="true")
    script = """
import jax
from drbx.cli import _report_cache
from drbx.runtime import configure_jax_runtime
_report_cache()
jax.config.update("jax_enable_compilation_cache", False)
assert configure_jax_runtime() is None
_report_cache()
"""
    output = subprocess.check_output([sys.executable, "-c", script], env=env, text=True, timeout=60)
    assert f"cache: {tmp_path}" in output and "cache: off" in output


def test_cache_reuse_depends_on_cpu_count_not_cpu_ids(tmp_path, monkeypatch):
    from drbx.runtime.performance import _compilation_cache_dir

    monkeypatch.delenv("DRBX_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0}, raising=False)
    single = _compilation_cache_dir()
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {2, 3})
    pair = _compilation_cache_dir()
    assert single != pair
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 1})
    assert _compilation_cache_dir() == pair
    monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "process_cpu_count", lambda: 1, raising=False)
    assert _compilation_cache_dir() == single
    monkeypatch.setenv("DRBX_CACHE_DIR", str(tmp_path))
    assert _compilation_cache_dir() == tmp_path


def test_cpu_guard_import_before_solver_modules() -> None:
    code = "import sys, drbx; assert 'solvax' in sys.modules"
    env = dict(os.environ, JAX_PLATFORMS="cpu", DRBX_DISABLE_COMPILATION_CACHE="1")
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
