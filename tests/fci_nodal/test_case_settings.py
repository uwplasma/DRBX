from dataclasses import replace

import pytest


def test_runtime_resolution_limits_and_overrides(runtime_module):
    runtime = runtime_module().RuntimeOptions()
    driver = runtime_module('case.case')
    assert driver._settings('mms_run', device='cpu')['XLA_FLAGS'].endswith('=1')
    runtime.check_first_milestone(16)
    with pytest.raises(ValueError, match='resolution 16 only'):
        runtime.check_first_milestone(32)
    varied = replace(runtime, owner_count=2, cpu_device_count=2,
                     first_milestone_resolution=32)
    settings = driver._settings('mms_run', device='cpu', host_cpu_devices=varied.cpu_device_count)
    assert settings['XLA_FLAGS'].endswith('=2')
    varied.check_first_milestone(32)
    varied.check_cpu_device_capacity(2)
    with pytest.raises(ValueError, match='needs that many CPU devices'):
        varied.check_cpu_device_capacity(1)


@pytest.mark.parametrize('override, expected', [({}, '2'), ({'stage_threads': 8}, '8')])
def test_stage_thread_environment(runtime_module, override, expected, monkeypatch):
    driver = runtime_module('case.case')
    monkeypatch.setattr(driver, "version", lambda _: "0.10.0")
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    assert driver._settings("build", device="cpu", **override) == {
        'NPROC': expected,
        'OMP_NUM_THREADS': expected,
        'OPENBLAS_NUM_THREADS': expected,
        'MKL_NUM_THREADS': expected,
        'VECLIB_MAXIMUM_THREADS': expected,
        'NUMEXPR_NUM_THREADS': expected,
        'TF_NUM_INTRAOP_THREADS': expected,
        'TF_NUM_INTEROP_THREADS': '1',
        'JAX_PLATFORMS': 'cpu',
        'JAX_ENABLE_X64': 'true',
        'CUDA_VISIBLE_DEVICES': '',
        'XLA_FLAGS': '--xla_force_host_platform_device_count=1',
    }

def test_build_launches_ray_devices_independently_of_runtime_owners(runtime_module, tmp_path, monkeypatch):
    from types import SimpleNamespace

    driver = runtime_module('case.case')
    options = SimpleNamespace(stage_threads=2, build_devices=4, owners=1)
    monkeypatch.setenv('JAX_NUM_CPU_DEVICES', '1')
    monkeypatch.setattr(driver, '_execute', lambda name, options, directory, inputs, settings: settings)
    settings = driver.build_case(options, tmp_path)
    assert settings['JAX_NUM_CPU_DEVICES'] == '4'
    assert settings['XLA_FLAGS'].endswith('=4')


def test_mms_worker_reuses_xla_flags_and_cache(runtime_module, monkeypatch):
    driver = runtime_module("case.case")
    monkeypatch.setenv("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    monkeypatch.setattr(driver, "version", lambda _: "0.10.0")
    settings = driver._settings("mms_run", device="gpu", host_cpu_devices=2)
    assert settings["XLA_FLAGS"] == "--xla_cpu_multi_thread_eigen=false --xla_force_host_platform_device_count=2"
    assert settings["JAX_BCOO_CUSPARSE_LOWERING"] == "true"
    assert settings["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert "JAX_ENABLE_COMPILATION_CACHE" not in settings
    assert "DRBX_DISABLE_COMPILATION_CACHE" not in settings


@pytest.mark.parametrize("stage", ["build", "mms_run"])
def test_older_workers_disable_cache(runtime_module, monkeypatch, stage):
    driver = runtime_module("case.case")
    monkeypatch.setattr(driver, "version", lambda _: "0.9.9")
    settings = driver._settings(stage, device="cpu")
    assert settings["JAX_ENABLE_COMPILATION_CACHE"] == "false"
    assert settings["DRBX_DISABLE_COMPILATION_CACHE"] == "1"


@pytest.mark.parametrize("device, owners, lib, capture", [
    ("gpu", 1, "0.12.1", True), ("gpu", 2, "0.12.1", False),
    ("cpu", 1, "0.12.1", False), ("gpu", 1, "0.10.0", False),
])
def test_command_buffer_policy(runtime_module, monkeypatch, device, owners, lib, capture):
    driver = runtime_module("case.case")
    monkeypatch.setattr(driver, "version", lambda _: lib)
    monkeypatch.delenv("XLA_FLAGS", raising=False)
    flags = driver._settings("mms_run", device=device, host_cpu_devices=owners)["XLA_FLAGS"]
    assert ("--xla_gpu_enable_command_buffer=+WHILE" in flags.split()) == capture

    override = "--xla_gpu_enable_command_buffer=-WHILE"
    monkeypatch.setenv("XLA_FLAGS", override)
    flags = driver._settings("mms_run", device=device, host_cpu_devices=owners)["XLA_FLAGS"]
    assert flags.split() == [override, f"--xla_force_host_platform_device_count={owners}"]
