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


def test_face_inputs_preserve_state_jump_and_padded_rows():
    left = jnp.array([[1., 0., 0.], [0., .5, .5]])
    right = jnp.array([[0., .25, .75], [1., 0., 0.]])
    state = jnp.arange(18.).reshape(3, 6)
    derivative = jnp.flip(state, axis=0)**2
    ell = jnp.array([2., 3.])
    mu = jnp.array([.6, 0.])
    meta = dict(owner_runtime.face_weights(ell, mu), valid=jnp.array([True, False]))

    face, jump = owner_runtime.face_inputs(left, right, meta, state, derivative)

    np.testing.assert_array_equal(face[0], ((left @ state + right @ state) / 2)[0])
    np.testing.assert_array_equal(face[1], [1., 1., 1., 0., 0., 0.])
    np.testing.assert_array_equal(jump, (right @ derivative - left @ derivative) * (ell**2 / 8)[:, None])
    np.testing.assert_allclose(meta["deposit_weight"], ell**2 * mu / 16)


@pytest.mark.parametrize("invalid,converged,message", [
    (1, True, "Invalid coupled owner Q record"),
    (0, False, "Coupled owner solve did not converge"),
])
def test_stage_status_rejects_invalid_records_and_failed_solves(invalid, converged, message):
    status = {"invalid_records": invalid, "polarization": {"converged": True},
              "ampere": {"converged": converged}}
    status["stage_ok"] = owner_operator._stage_ok(status)
    with pytest.raises(ArithmeticError, match=message):
        _mms_stages._solver_scalars(status)


def test_stage_checks_only_read_the_combined_decision_on_success():
    class DeviceScalar:
        def __bool__(self):
            pytest.fail("unexpected host status read")

        __int__ = __bool__

    aux = dict(stage_ok=True, needs_root_recovery=DeviceScalar(), invalid_records=DeviceScalar(),
               ampere=dict(converged=DeviceScalar()), polarization=dict(converged=DeviceScalar()))
    checked = _mms_stages._with_root_recovery(lambda: (1, aux), lambda: pytest.fail("retry"))
    assert checked()[1] is aux


def test_root_retry_alone_prevents_acceptance():
    aux = dict(invalid_records=0, ampere=dict(converged=True), polarization=dict(converged=True))
    assert owner_operator._stage_ok(aux)
    assert not owner_operator._stage_ok(dict(aux, needs_root_recovery=True))


@pytest.mark.parametrize("retry", [False, True])
def test_stage_rejects_failed_polarization_including_after_retry(retry):
    def evaluate(recover):
        aux = dict(invalid_records=int(recover), ampere=dict(converged=True),
                   polarization=dict(converged=False), needs_root_recovery=recover)
        aux["stage_ok"] = jax.jit(owner_operator._stage_ok)(aux)
        return None, aux

    checked = _mms_stages._with_root_recovery(lambda: evaluate(retry), lambda: evaluate(False))
    with pytest.raises(ArithmeticError, match="solve did not converge"):
        checked()


def test_batched_stage_reports_preserve_types_order_and_replicated_values():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    mesh = Mesh(np.array(jax.devices("cpu")[:2]), ("records",))
    replicated = NamedSharding(mesh, PartitionSpec())

    def entry(i):
        return dict(ampere=dict(iterations=i, converged=True, relative_residual=2.**-i),
                    polarization=dict(iterations=2*i, converged=True))

    expected = [[entry(3*i+j) for j in range(3)] for i in range(33)]
    stages = []
    for batch in (expected[:32], expected[32:]):
        pending = jax.device_put(batch, replicated)
        _mms_stages._flush_reports(pending, stages)
        assert not pending
    assert json.dumps(stages, sort_keys=True) == json.dumps(expected, sort_keys=True)


@pytest.mark.parametrize("override, width", [(None, 4), (6, 6)])
def test_face_record_chunk_reaches_scan(monkeypatch, override, width):
    q = SimpleNamespace(mesh=object(), params=(1., 1836.), rhs_chunk=4, arrays=lambda: ())
    ctx = SimpleNamespace(nodal=SimpleNamespace(structure=SimpleNamespace(P=1)), shifted=object())
    resolution = SimpleNamespace(
        plan=SimpleNamespace(ctx=ctx, opts=None, wall_ops=None, params=SimpleNamespace(D=np.zeros(6))),
        q=q, slabs=SimpleNamespace(capacity=1),
        wall_grid=SimpleNamespace(wall_per_plane=1), node_active=None, hit_active=None,
    )
    monkeypatch.setattr(owner_operator, "perpendicular_partition_specs", lambda _: ())
    monkeypatch.setattr(jax, "shard_map", lambda fn, **_: fn)
    monkeypatch.setattr(jax, "jit", lambda fn, **kwargs: fn)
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
    with pytest.raises(ValueError, match="1 owner.*JAX sees 0.*GPU build matching the installed JAX"):
        _mms_stages.run({"device": "gpu", "runtime": RuntimeOptions()}, None, {})


def test_gpu_selection_takes_one_visible_device_per_owner(monkeypatch):
    devices = [Device("gpu", 3), Device("gpu", 1), Device("gpu", 2)]
    monkeypatch.setattr(jax, "devices", lambda _: devices)
    assert _mms_stages._gpus(jax, 1) == (devices[0],)
    assert _mms_stages._gpus(jax, 2) == tuple(devices[:2])
    with pytest.raises(ValueError, match="4 owner.*need 4 visible GPU.*JAX sees 3"):
        _mms_stages._gpus(jax, 4)


@pytest.mark.parametrize("launch, message", [
    ("per_owner", "require local launch mode"),
    ("scheduler", "require local launch mode"),
])
def test_run_mms_refuses_unsupported_gpu_layout(tmp_path, monkeypatch, launch, message):
    from drbx.fci_nodal.case.storage import CaseWriter
    with CaseWriter(tmp_path/"case.nc",dict(owners=2)) as writer:
        writer.write("grid/owner_plane_offsets",np.array([0,4,8]))
    with pytest.raises(ValueError, match=message):
        driver.run_mms(tmp_path, dict(runtime=RuntimeOptions(), device="gpu", launch_mode=launch))


@pytest.mark.parametrize("settings, selected", [({}, "shifted"), ({"ampere_preconditioner": "plane"}, "plane")])
def test_programmatic_mms_shares_ampere_selection_with_loader_and_actions(tmp_path, monkeypatch, settings, selected):
    from drbx.fci_nodal.case.storage import CaseWriter
    from drbx.fci_nodal.drb import owner_load
    from drbx.fci_nodal.mms import evolved, prepare

    with CaseWriter(tmp_path / "case.nc", dict(owners=1, resolution=16)) as writer:
        writer.write("grid/owner_plane_offsets", np.array([0, 16]))

    def load(reader, runtime, *, devices, mms, ampere_preconditioner, wall_law):
        assert mms
        assert wall_law == "conducting_wall"
        return SimpleNamespace(preconditioner=ampere_preconditioner)

    calls = []

    def actions(resolution, *, switches, face_record_chunk, optimistic_recovery=False,
                ampere_rtol=None, ampere_preconditioner="shifted", stage_status_only=False):
        assert stage_status_only
        assert resolution.preconditioner == ampere_preconditioner == selected
        calls.append(optimistic_recovery)

        def evaluate(*args):
            return None, {"stage_ok": not optimistic_recovery, "needs_root_recovery": optimistic_recovery,
                          "invalid_records": 0,
                          "ampere": {"converged": True}, "polarization": {"converged": True}}

        return evaluate, evaluate, None

    class StaticRhsEvaluated(Exception):
        pass

    def stop_after_static_rhs(out, resolution, arrays, *, name):
        assert name == "rhs"
        assert calls == [True, False]
        raise StaticRhsEvaluated

    def execute(stage, options, out, inputs, environment):
        assert stage == "mms_run"
        return _mms_stages.run(options, out, inputs)

    monkeypatch.setattr(owner_load, "load_case_resolution", load)
    monkeypatch.setattr(owner_operator, "owner_actions", actions)
    monkeypatch.setattr(prepare, "prepare_case_rows", lambda *a, **kw: (None, None))
    monkeypatch.setattr(evolved, "owner_stage",
                        lambda *a, **kw: lambda t: SimpleNamespace(exact=None, wall=None))
    monkeypatch.setattr(_mms_stages, "_write_rows", stop_after_static_rhs)
    monkeypatch.setattr(driver, "_execute", execute)
    with pytest.raises(StaticRhsEvaluated):
        driver.run_mms(tmp_path, dict(runtime=RuntimeOptions(), wall_law="conducting_wall",
                                     field_profile="wall_flat_temperature", capture_static_rhs=True, **settings),
                       reference=object())
