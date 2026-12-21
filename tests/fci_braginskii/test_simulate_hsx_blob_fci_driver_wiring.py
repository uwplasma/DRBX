"""Focused driver-contract tests for the selectable HSX FCI path.

These tests intentionally stop before expensive metric fitting or time
integration.  They verify the driver owns the selection, map validation, and
explicit map operand plumbing; the mapped operator implementation is tested
in the DRBX library tests.
"""

import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


REPOSITORY = Path(__file__).resolve().parents[2]
DRIVER_PATH = REPOSITORY / "src" / "drbx" / "fci_braginskii" / "run.py"
DRIVER_SOURCE = Path(__file__).resolve().parents[2] / "src" / "drbx" / "fci_braginskii" / "run.py"


def _tree() -> ast.Module:
    return ast.parse(DRIVER_SOURCE.read_text())


def _function(tree: ast.AST, name: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == name
    )


def _driver_module():
    spec = importlib.util.spec_from_file_location("hsx_driver_fci_wiring", DRIVER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _install_toroidal_rlp_mocks(monkeypatch, hsx):
    descriptor = object()
    fields = np.zeros((4, 8, 12, hsx.RLP_PACKED_FIELD_COUNT))
    monkeypatch.setattr(
        hsx,
        "build_sharded_polar_angular_agglomeration_payload",
        lambda *_a, **_k: (descriptor, fields),
    )
    return descriptor


def _sharded_geometry():
    return SimpleNamespace(
        global_shape=(4, 8, 12),
        shard_counts=(1, 1, 1),
        maps_valid=True,
        map_fields=np.zeros((4, 8, 12, 8)),
        cell_fields=object(),
        domain=SimpleNamespace(
            layout=SimpleNamespace(owned_shape=(4, 8, 12), cell_halo_shape=(6, 10, 14)),
            periodic_axes=(False, True, True),
            axis_regular_axes=(True, False, False),
        ),
    )


def _main_error(hsx, **config) -> str:
    def fail(message):
        raise SystemExit(message)

    with pytest.raises(SystemExit) as error:
        hsx.run(hsx.HsxBlobConfig(**config), fail=fail)
    return str(error.value)


def test_periodic_checkpoint_interval_is_validated_before_lowering(fake_geometry_artifact):
    hsx = _driver_module()
    path, _ = fake_geometry_artifact(hsx)
    assert "must be nonnegative" in _main_error(hsx, geometry=path, checkpoint_every=-1)


def test_periodic_checkpoint_is_step_indexed_and_plumbed_to_full_run():
    source = DRIVER_SOURCE.read_text()
    run = _function(_tree(), "run_full_eb")
    argument_names = [argument.arg for argument in run.args.args]
    argument_names.extend(argument.arg for argument in run.args.kwonlyargs)
    assert "checkpoint_every" in argument_names
    assert "checkpoint_step{int(step):06d}" in source
    assert "checkpoint_every=int(args.checkpoint_every)" in source
    assert "periodic_checkpoint=True" in source


def test_periodic_checkpoint_payload_is_atomic_and_restartable(tmp_path):
    hsx = _driver_module()
    shape = (2, 3, 4)
    fields = {
        name: np.full(shape, index + 0.25, dtype=np.float64)
        for index, name in enumerate(hsx.FciDrbEBState.__dataclass_fields__)
    }
    checkpoint = tmp_path / "run.checkpoint_step000025.npz"
    hsx._atomic_save_npz(
        checkpoint,
        **fields,
        time=np.asarray(0.0125, dtype=np.float64),
        step=np.asarray(25, dtype=np.int64),
    )
    assert checkpoint.is_file()
    assert not tuple(tmp_path.glob(f".{checkpoint.name}.*.npz"))

    state, restart_time = hsx._load_restart_state(
        checkpoint,
        resolution=shape,
        frame=-1,
    )
    assert restart_time == pytest.approx(0.0125)
    for name, expected in fields.items():
        np.testing.assert_array_equal(getattr(state, name), expected)


def test_materialized_cell_checkpoint_restores_exact_owner_values():
    hsx = _driver_module()
    shape = (2, 2, 1)
    owner_index = np.stack(np.indices(shape, dtype=np.int32), axis=-1)
    owner_index[1, 0, 0] = (0, 0, 0)
    owner_mask = np.ones(shape, dtype=bool)
    owner_mask[1, 0, 0] = False
    host = SimpleNamespace(
        topology=SimpleNamespace(
            owner_index=owner_index,
            is_active_owner=owner_mask,
        )
    )
    fields = {}
    for index, name in enumerate(hsx.FciDrbEBState.__dataclass_fields__):
        value = index + np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
        value[1, 0, 0] = value[0, 0, 0]
        fields[name] = value
    state = hsx.FciDrbEBState(**fields)

    restored, reused = hsx._restore_materialized_cell_owner_state(state, host)

    assert reused
    for name, value in fields.items():
        np.testing.assert_array_equal(
            getattr(restored, name), np.where(owner_mask, value, 0.0)
        )


def test_noncanonical_cell_checkpoint_uses_aggregation_fallback():
    hsx = _driver_module()
    shape = (2, 2, 1)
    owner_index = np.stack(np.indices(shape, dtype=np.int32), axis=-1)
    owner_index[1, 0, 0] = (0, 0, 0)
    owner_mask = np.ones(shape, dtype=bool)
    owner_mask[1, 0, 0] = False
    host = SimpleNamespace(
        topology=SimpleNamespace(
            owner_index=owner_index,
            is_active_owner=owner_mask,
        )
    )
    fields = {
        name: np.zeros(shape, dtype=np.float64)
        for name in hsx.FciDrbEBState.__dataclass_fields__
    }
    fields["density"][1, 0, 0] = 1.0
    state = hsx.FciDrbEBState(**fields)

    candidate, reused = hsx._restore_materialized_cell_owner_state(state, host)

    assert not reused
    assert candidate is state


def test_non_toroidal_geometry_artifact_is_rejected(fake_geometry_artifact):
    hsx = _driver_module()
    path, _ = fake_geometry_artifact(hsx, topology="square")
    message = _main_error(hsx, geometry=path)
    assert "could not load geometry artifact" in message
    assert "the HSX backend requires a toroidal geometry artifact" in message
    assert "got topology 'square'" in message


def test_toroidal_artifact_without_rlp_topology_is_rejected(fake_geometry_artifact):
    hsx = _driver_module()
    path, artifact = fake_geometry_artifact(hsx)
    artifact.polar_angular_geometry = None
    assert "RLP topology" in _main_error(hsx, geometry=path)


def test_every_geometry_assembling_kernel_has_a_map_operand_and_spec():
    tree = _tree()
    run = _function(tree, "run_full_eb")
    kernel_names = {
        "reconstruct_initial_phi_kernel",
        "full_imex_advance",
        "inspect_state",
    }
    kernels = {
        node.name: node
        for node in ast.walk(run)
        if isinstance(node, ast.FunctionDef) and node.name in kernel_names
    }
    assert kernels.keys() == kernel_names
    for name, kernel in kernels.items():
        arguments = {
            argument.arg
            for argument in (
                *kernel.args.posonlyargs,
                *kernel.args.args,
                *kernel.args.kwonlyargs,
            )
        }
        assert "map_fields_owned" in arguments, name
        assert "control_volume_fields_owned" in arguments, name
        source = ast.get_source_segment(DRIVER_SOURCE.read_text(), kernel)
        assert source is not None

    shard_maps = [
        node
        for node in ast.walk(run)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "shard_map"
    ]
    # Each runtime geometry kernel carries cell geometry and map geometry as
    # separate leading-axis-sharded operands.  The map-only coordinate path
    # still receives the same zero placeholder and disables it at assembly.
    for call in shard_maps:
        in_specs = next(keyword.value for keyword in call.keywords if keyword.arg == "in_specs")
        if isinstance(in_specs, ast.Tuple):
            geometry_specs = [
                value
                for value in in_specs.elts
                if isinstance(value, ast.Name) and value.id == "geometry_spec"
            ]
            if geometry_specs:
                assert len(geometry_specs) >= 2

    assemble_calls = [
        node
        for node in ast.walk(run)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "assemble_local_fci_geometry"
    ]
    assert len(assemble_calls) == 1
    assert all(len(call.args) >= 3 for call in assemble_calls)
    assert all(
        any(
            isinstance(node, ast.Name) and node.id == "map_fields_owned"
            for node in ast.walk(call)
        )
        for call in assemble_calls
    )


def test_geometry_only_lowers_the_artifact_and_stops(monkeypatch, fake_geometry_artifact):
    hsx = _driver_module()
    path, artifact = fake_geometry_artifact(hsx)
    monkeypatch.setattr(hsx, "make_shard_mesh", lambda *_: object())
    _install_toroidal_rlp_mocks(monkeypatch, hsx)
    lowering_calls = []
    monkeypatch.setattr(
        hsx,
        "build_local_fci_geometries",
        lambda *args, **kwargs: lowering_calls.append((args, kwargs)) or _sharded_geometry(),
    )
    monkeypatch.setattr(
        hsx, "run_full_eb", lambda *_a, **_k: pytest.fail("--geometry-only must not run")
    )

    hsx.run(hsx.HsxBlobConfig(geometry=path, geometry_only=True, map_interpolation="cubic"))

    assert [args[0] for args, _ in lowering_calls] == [artifact.geometry]
    assert lowering_calls[0][1]["map_interpolation"] == "cubic"


def test_fci_main_passes_production_scheme_and_metadata_to_run(
    monkeypatch, fake_geometry_artifact
):
    hsx = _driver_module()
    path, _ = fake_geometry_artifact(hsx, metadata={"metric_radial_degree": 17})
    monkeypatch.setattr(hsx, "make_shard_mesh", lambda *_: object())
    _install_toroidal_rlp_mocks(monkeypatch, hsx)
    monkeypatch.setattr(hsx, "build_local_fci_geometries", lambda *_a, **_k: _sharded_geometry())
    monkeypatch.setattr(hsx, "build_initial_state", lambda *_a, **_k: object())
    monkeypatch.setattr(hsx, "_aggregate_initial_owner_state", lambda state, _host: state)
    monkeypatch.setattr(hsx, "_assert_owner_sparse", lambda *_a, **_k: None)
    calls = []
    monkeypatch.setattr(hsx, "run_full_eb", lambda *args, **kwargs: calls.append(kwargs))

    hsx.run(hsx.HsxBlobConfig(geometry=path, num_steps=1, final_time=1e-6, checkpoint_every=17))
    assert calls
    metadata = calls[0]["run_metadata"]
    assert calls[0]["parallel_operator_scheme"] == "fci"
    assert metadata["parallel_operator_scheme"] == "fci"
    assert metadata["geometry"] == str(path.resolve())
    assert metadata["geometry_manifest_sha256"] == hashlib.sha256(b"{}").hexdigest()
    assert metadata["fci_trace_substeps"] == 7
    assert metadata["metric_radial_degree"] == 17
    assert metadata["map_interpolation"] == "bilinear"
    assert metadata["angular_owner_profile"] == "geometry-artifact"
    assert calls[0]["checkpoint_every"] == 17
    assert calls[0]["control_volume_descriptor"] is not None
    assert calls[0]["control_volume_fields_host"].shape == (
        4,
        8,
        12,
        hsx.RLP_PACKED_FIELD_COUNT,
    )


def test_production_split_metadata_contract_is_recorded():
    source = DRIVER_SOURCE.read_text()
    assert '"flux_framework": "production-split"' in source
    assert '"flux_framework_source": "fixed production configuration"' in source
    assert '"curvature_operator": "production-characteristic-owner-face"' in source
    assert '"curvature_operator_source": "fixed production method"' in source
    assert '"parallel_material_scheme": "production-path"' in source
    assert (
        '"parallel_material_scheme_source": "fixed production configuration"'
        in source
    )
    assert '"production_characteristic_solver": "canonical-face-state"' in source
    assert '"production_characteristic_solver_source": "fixed production method"' in source
    assert "DRBX_PRODUCTION_CHARACTERISTIC_SOLVER" not in source


@pytest.mark.parametrize("process_index", [0, 1])
@pytest.mark.parametrize("quiet", [None, True, False], ids=["default", "quiet", "verbose"])
def test_hsx_deck_status_and_artifacts(
    monkeypatch, tmp_path, capsys, fake_geometry_artifact, process_index, quiet
):
    import drbx
    import jax
    from drbx.fci_braginskii import run as hsx
    from drbx.fci_braginskii.geometry_build import fci_simulation_geometry, hsx_simulation_geometry

    monkeypatch.setattr(jax, "process_index", lambda: process_index)
    fake_geometry_artifact(hsx)
    _install_toroidal_rlp_mocks(monkeypatch, hsx)
    monkeypatch.setattr(hsx, "make_shard_mesh", lambda *_: object())
    monkeypatch.setattr(hsx, "build_local_fci_geometries", lambda *_a, **_k: _sharded_geometry())
    monkeypatch.setattr(hsx, "build_initial_state", lambda *_a, **_k: object())
    monkeypatch.setattr(hsx, "_aggregate_initial_owner_state", lambda state, _host: state)
    monkeypatch.setattr(hsx, "_assert_owner_sparse", lambda *_a, **_k: None)
    monkeypatch.setattr(
        fci_simulation_geometry,
        "audit_fci_simulation_geometry_checksums",
        lambda path: {"valid": (path / "manifest.json").is_file()},
    )
    builds = []

    def build_geometry(config, *, say):
        say("[geometry] fitting scalar-potential coordinate")
        config.output.mkdir(parents=True)
        (config.output / "manifest.json").write_text("{}")
        builds.append(config.output)

    def integrate(_state, *, say, num_steps, timestep, output_path, **_kwargs):
        for step in range(1, num_steps + 1):
            say(f"step {step}/{num_steps}")
        np.savez(output_path, time=timestep * np.arange(num_steps + 1))

    monkeypatch.setattr(hsx_simulation_geometry, "build_hsx_simulation_geometry", build_geometry)
    monkeypatch.setattr(hsx, "run_full_eb", integrate)
    history = tmp_path / "history.npz"
    deck = {
        "model": {"backend": "fci_braginskii"},
        "geometry": {"resolution": [4, 8, 12], "cache_dir": str(tmp_path / "cache")},
        "fci_braginskii": {"output": str(history), "num_steps": 2, "final_time": 0.002},
    }
    kwargs = {} if quiet is None else {"quiet": quiet}
    for cache_state in ("miss", "hit"):
        written = None if process_index else {"case_name": "fci_braginskii", "backend": "fci_braginskii",
                                              "paths": [str(history.resolve())]}
        assert drbx.run(deck, **kwargs) == written
        captured = capsys.readouterr()
        assert captured.err == ""
        if quiet is False and process_index == 0:
            assert f"[geometry-cache] {cache_state}" in captured.out
            assert ("fitting scalar-potential coordinate" in captured.out) == (cache_state == "miss")
            assert "num_steps=2" in captured.out
            assert "step 1/2" in captured.out and "step 2/2" in captured.out
        else:
            assert captured.out == ""

    assert len(builds) == 1 and (builds[0] / "manifest.json").is_file()
    with np.load(history) as data:
        np.testing.assert_allclose(data["time"], [0.0, 0.001, 0.002])
