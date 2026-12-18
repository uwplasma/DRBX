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


@pytest.mark.parametrize("switch,value", [
    ("DRBX_DISABLE_COMPILATION_CACHE", "1"),
    ("JAX_ENABLE_COMPILATION_CACHE", "false"),
])
def test_explicit_cache_opt_out_disables_a_preconfigured_cache(tmp_path, switch, value):
    repo_root = Path(__file__).resolve().parents[1]
    jax_cache = tmp_path / "jax-cache"
    drbx_cache = tmp_path / "drbx-cache"
    env = {
        **os.environ,
        "PYTHONPATH": str(repo_root / "src"),
        "JAX_PLATFORMS": "cpu",
        "JAX_COMPILATION_CACHE_DIR": str(jax_cache),
        "JAX_ENABLE_COMPILATION_CACHE": "true",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "0",
        "DRBX_CACHE_DIR": str(drbx_cache),
    }
    env.pop("DRBX_DISABLE_COMPILATION_CACHE", None)
    env.pop("DRBX_HOST_DEVICE_COUNT", None)
    env[switch] = value
    script = textwrap.dedent(
        """
        import jax
        import jax.numpy as jnp
        from drbx.runtime import configure_jax_runtime

        assert configure_jax_runtime() is None
        assert not jax.config.jax_enable_compilation_cache
        jax.jit(lambda x: x * x + 2)(jnp.arange(64)).block_until_ready()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert not list(jax_cache.glob("*"))
    assert not list(drbx_cache.glob("*"))


@pytest.mark.parametrize(
    "version, enabled",
    [("0.4.38", True), ("0.5.3", False), ("0.6.0rc1", False),
     ("0.6.0.dev20250101", False), ("0.6.1", True), ("0.12.0rc1", True)],
)
def test_cache_policy_accepts_jax_release_suffixes(tmp_path, monkeypatch, version, enabled):
    import jax
    from jax.experimental.compilation_cache import compilation_cache

    from drbx.runtime import configure_jax_runtime

    updates = {}
    monkeypatch.setattr(jax, "__version__", version)
    monkeypatch.setattr(jax.config, "update", updates.__setitem__)
    monkeypatch.setattr(compilation_cache, "set_cache_dir", lambda _: None)
    monkeypatch.delenv("DRBX_DISABLE_COMPILATION_CACHE", raising=False)
    monkeypatch.delenv("JAX_ENABLE_COMPILATION_CACHE", raising=False)
    monkeypatch.delenv("DRBX_HOST_DEVICE_COUNT", raising=False)
    monkeypatch.setenv("DRBX_PRECISION", "float64")
    monkeypatch.setenv("DRBX_CACHE_DIR", str(tmp_path / "cache"))

    assert (configure_jax_runtime() is not None) == enabled
    assert updates["jax_enable_compilation_cache"] == enabled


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


def test_configured_jax_cache_is_respected(tmp_path, monkeypatch):
    import jax
    from drbx.runtime import configure_jax_runtime

    monkeypatch.delenv("DRBX_CACHE_DIR", raising=False)
    monkeypatch.delenv("DRBX_DISABLE_COMPILATION_CACHE", raising=False)
    monkeypatch.delenv("JAX_ENABLE_COMPILATION_CACHE", raising=False)
    monkeypatch.setattr(jax, "__version__", "0.12.0")
    old = jax.config.jax_compilation_cache_dir, jax.config.jax_enable_compilation_cache
    try:
        jax.config.update("jax_compilation_cache_dir", str(tmp_path))
        jax.config.update("jax_enable_compilation_cache", True)
        assert configure_jax_runtime() == tmp_path
        jax.config.update("jax_enable_compilation_cache", False)
        assert configure_jax_runtime() is None
    finally:
        jax.config.update("jax_compilation_cache_dir", old[0])
        jax.config.update("jax_enable_compilation_cache", old[1])
