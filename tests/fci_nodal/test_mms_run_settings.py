from dataclasses import dataclass
import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from drbx.fci_nodal.case import case as driver, _mms_stages
from drbx.fci_nodal.drb import Switches, owner_operator
from drbx.fci_nodal.operators.parallel import owner_products, owner_runtime
from drbx.fci_nodal.options import RuntimeOptions


@pytest.mark.parametrize("override, width", [(None, 4), (6, 6)])
def test_face_record_chunk_reaches_scan(monkeypatch, override, width):
    q = SimpleNamespace(mesh=object(), params=(1., 1836.), rhs_chunk=4, arrays=lambda: ())
    ctx = SimpleNamespace(nodal=SimpleNamespace(structure=SimpleNamespace(P=1)))
    resolution = SimpleNamespace(
        plan=SimpleNamespace(ctx=ctx, opts=None, wall_ops=None), q=q, slabs=SimpleNamespace(capacity=1),
        wall_grid=SimpleNamespace(wall_per_plane=1), node_active=None, hit_active=None,
    )
    monkeypatch.setattr(owner_operator, "perpendicular_partition_specs", lambda _: ())
    monkeypatch.setattr(jax, "shard_map", lambda fn, **_: fn)
    monkeypatch.setattr(jax, "jit", lambda fn: fn)
    monkeypatch.setattr(owner_runtime.rr, "reduce_status", lambda status: status)
    widths = []

    def scan(body, status, records):
        faces, jumps, ids = records
        assert faces.shape == jumps.shape == (2, width, 6)
        assert ids.shape == (2, width)
        widths.append(ids.shape[1])
        return status, faces

    def coupled_action(mesh, params, chunk, *, robust):
        assert robust
        face = jnp.ones((7, 6))
        records = owner_runtime.coupled_records(mesh, params, chunk)
        records(face, face, jnp.arange(7))

    monkeypatch.setattr(jax.lax, "scan", scan)
    monkeypatch.setattr(owner_operator, "coupled_action", coupled_action)
    owner_operator.owner_actions(resolution, switches=Switches(), face_record_chunk=override)
    assert widths == [width]


@dataclass(frozen=True)
class Device:
    platform: str
    id: int = 0


@pytest.mark.parametrize("devices, message", [
    ([Device("gpu")], "mesh construction reached"),
    ([Device("tpu")], "CPU or GPU device"),
    ([Device("cpu"), Device("gpu")], "CPU or GPU device"),
    ([Device("gpu"), Device("gpu")], "distinct CPU or GPU device"),
])
def test_owner_products_platform_guard(tmp_path, monkeypatch, devices, message):
    reader = SimpleNamespace(metadata=dict(owners=len(devices),resolution=16,symmetry="none",
        nfp=1,tau=1.,mu=1836.))

    class MeshReached(Exception):
        pass

    def mesh(selected, axes):
        assert selected.tolist() == devices
        assert axes == ("records",)
        raise MeshReached("mesh construction reached")

    monkeypatch.setattr(owner_products, "Mesh", mesh)
    error = MeshReached if devices == [Device("gpu")] else ValueError
    with pytest.raises(error, match=message):
        owner_products.load_owner_parallel(reader, RuntimeOptions(owner_count=len(devices)), devices=devices)


@pytest.mark.parametrize("missing_backend", [False, True])
def test_gpu_run_refuses_missing_device(monkeypatch, missing_backend):
    def devices(platform):
        assert platform == "gpu"
        if missing_backend:
            raise RuntimeError("CUDA backend unavailable")
        return []

    monkeypatch.setattr(jax, "devices", devices)
    with pytest.raises(ValueError, match="No GPU is visible to JAX.*GPU build matching the installed JAX"):
        _mms_stages.run({"device": "gpu", "runtime": RuntimeOptions()}, None, {})


def test_gpu_selection_uses_one_visible_device_per_owner(monkeypatch):
    devices = [Device("gpu", 3), Device("gpu", 1), Device("gpu", 2)]
    monkeypatch.setattr(jax, "devices", lambda _: devices)
    assert _mms_stages._gpus(jax, 2) == devices[:2]
    with pytest.raises(ValueError, match=r"4 owner\(s\) need 4 visible GPU\(s\); JAX sees 3"):
        _mms_stages._gpus(jax, 4)


@pytest.mark.parametrize("launch, visible", [("local", ""), ("per_owner", "0"), ("scheduler", "0")])
def test_auto_device_uses_cpu_without_a_local_allocation(monkeypatch, launch, visible):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

    def probe(*args, **kwargs):
        pytest.fail("GPU probe should be skipped")

    monkeypatch.setattr(driver.subprocess, "run", probe)
    assert driver._auto_device(launch, 2, 4) == "cpu"


@pytest.mark.parametrize("returncode, expected", [(0, "gpu"), (1, "cpu")])
def test_auto_device_probes_owner_capacity(monkeypatch, returncode, expected):
    import importlib.util

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: object())

    def probe(command, *, env, **kwargs):
        assert "jax.devices('gpu')" in command[-1]
        assert env["CUDA_VISIBLE_DEVICES"] == "2,3"
        assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
        return SimpleNamespace(returncode=returncode, stdout='["A", "B"]')

    monkeypatch.setattr(driver.subprocess, "run", probe)
    assert driver._auto_device("local", 2, 4) == expected


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_run_mms_resolves_auto_from_published_owner_count(tmp_path, monkeypatch, capsys, device):
    from drbx.fci_nodal.case.storage import CaseWriter

    with CaseWriter(tmp_path / "case.nc", {"owners": 2}):
        pass

    def auto(launch, owners, threads):
        assert (launch, owners, threads) == ("local", 2, 4)
        return device

    def execute(name, options, out, inputs, env):
        assert options.get("device", "cpu") == device
        assert options["runtime"].owner_count == 2
        assert (env["JAX_PLATFORMS"] == "cuda,cpu") == (device == "gpu")
        return {"steps": 1}

    monkeypatch.setattr(driver, "_auto_device", auto)
    monkeypatch.setattr(driver, "_execute", execute)
    assert driver.run_mms(tmp_path, {"runtime": RuntimeOptions(), "device": "auto"},
                          stage_threads=4, reference=object()) == {"steps": 1}
    output = capsys.readouterr().out
    assert f"MMS route: {device}, local, 2 owner(s), owner PCG, Ampère plane." in output
    override = "cpu" if device == "gpu" else "gpu"
    assert f'Override with mms.device = "{override}".' in output
