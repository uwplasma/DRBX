from dataclasses import replace

import pytest


def test_runtime_resolution_limits_and_overrides(runtime_module):
    runtime = runtime_module().RuntimeOptions()
    driver = runtime_module('case.case')
    assert driver._settings('mms_run')['XLA_FLAGS'].endswith('=1')
    runtime.check_mms_owner_count(16, 2)
    with pytest.raises(ValueError, match='one owner'):
        runtime.check_mms_owner_count(32, 2)
    runtime.check_first_milestone(16)
    with pytest.raises(ValueError, match='resolution 16 only'):
        runtime.check_first_milestone(32)
    varied = replace(runtime, owner_count=2, cpu_device_count=2, single_owner_from_resolution=None,
                     first_milestone_resolution=32)
    assert driver._settings('mms_run', host_cpu_devices=varied.cpu_device_count)['XLA_FLAGS'].endswith('=2')
    varied.check_mms_owner_count(32, 2)
    varied.check_first_milestone(32)
    varied.check_cpu_device_capacity(2)
    with pytest.raises(ValueError, match='needs that many CPU devices'):
        varied.check_cpu_device_capacity(1)


@pytest.mark.parametrize('override, expected', [({}, '2'), ({'stage_threads': 8}, '8')])
def test_stage_thread_environment(runtime_module, override, expected):
    driver = runtime_module('case.case')
    for stage in ("build", "mms_run"):
        assert driver._settings(stage, **override) == {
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
            'JAX_ENABLE_COMPILATION_CACHE': 'false',
            'DRBX_DISABLE_COMPILATION_CACHE': '1',
            'CUDA_VISIBLE_DEVICES': '',
            'XLA_FLAGS': '--xla_force_host_platform_device_count=1',
        }
