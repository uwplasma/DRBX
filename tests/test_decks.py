"""Every model runs from a TOML deck: example decks, outputs, schema errors, restart."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from drbx.cli import main as drbx_main
from drbx.deck import BACKENDS, load_deck
from tests.docs.test_deck_reference import documented_outputs

INPUTS = Path(__file__).resolve().parents[1] / "examples" / "inputs"
REDUCED = set(BACKENDS) - {"fci_braginskii"}


def _backend(path):
    try:
        return load_deck(path)[0]
    except ValueError:  # BOUT-style deck without [model] backend
        return None


REDUCED_DECKS = [p for p in sorted(INPUTS.glob("*.toml")) if _backend(p) in REDUCED]


def deck(tmp_path, body, name="deck.toml"):
    path = tmp_path / name
    path.write_text(body)
    return path


@pytest.mark.parametrize("example", REDUCED_DECKS, ids=lambda p: p.stem)
def test_example_deck_runs_and_writes_the_documented_outputs(example, tmp_path, capsys):
    backend, case = _backend(example), example.stem
    assert drbx_main(["run", str(example), "--output-dir", str(tmp_path), "--quiet"]) == 0
    if backend == "stellarator_turbulence":
        assert "[turbulence]" not in capsys.readouterr().out
    summary = json.loads((tmp_path / f"{case}_summary.json").read_text())
    assert summary["backend"] == backend and summary["case_name"] == case
    arrays_documented, results_documented = documented_outputs(backend)
    electromagnetic = summary["config"].get("physics", {}).get("electromagnetic", False)  # adds A_par arrays and energies
    arrays_documented |= {"apar_frames", "energies"} if electromagnetic else set()
    results_documented |= {"final_energy_components"} if electromagnetic else set()
    with np.load(tmp_path / f"{case}_arrays.npz") as data:
        assert set(data.files) == arrays_documented
        assert all(np.all(np.isfinite(data[name])) for name in data.files if data[name].dtype.kind == "f")
    assert set(summary["results"]) == results_documented


def test_gallery_lists_every_example_deck_and_shows_one_in_full():
    page = (INPUTS.parents[1] / "docs" / "decks.md").read_text()
    for deck in INPUTS.glob("*.toml"):
        assert f"examples/inputs/{deck.name}" in page, deck.name
    assert (INPUTS / "hasegawa_wakatani.toml").read_text().strip() in page


def test_hsx_example_deck_resolves_and_inspect_prints_it(capsys):
    assert drbx_main(["inspect", str(INPUTS / "hsx_fci_blob.toml")]) == 0
    out = capsys.readouterr().out
    assert "fci_braginskii.gmres_preconditioner = 'auto'" in out and "geometry.resolution = (16, 16, 16)" in out


def test_hsx_gmres_preconditioner_is_a_deck_key(tmp_path):
    body = '[model]\nbackend = "fci_braginskii"\n[fci_braginskii]\ngeometry = "g"\n'
    assert load_deck(deck(tmp_path, body + 'gmres_preconditioner = "none"\n'))[1]["fci_braginskii"].gmres_preconditioner == "none"
    with pytest.raises(ValueError, match="gmres_preconditioner must be one of"):
        load_deck(deck(tmp_path, body + 'gmres_preconditioner = "jacobi"\n'))


@pytest.mark.parametrize(
    "body, message",
    [
        ('[model]\nbackend = "nope"\n', "backend must be one of"),
        ('[model]\nbackend = "hasegawa_wakatani"\n[hasegawa_wakatani]\nalpha = 1\n', r"unknown \[hasegawa_wakatani\] key.*valid keys.*adiabaticity"),
        ('[model]\nbackend = "hasegawa_wakatani"\n[bogus]\n', "unknown table"),
        ('[model]\nbackend = "hasegawa_wakatani"\n[grid]\nn = 2.5\n', "n must be int"),
        ('[model]\nbackend = "sol_flux_tube"\n', r"\[open_slab\] shape is required"),
        ('[model]\nbackend = "stellarator_turbulence"\n[run]\nsteps = 1\ndt = 1\n', "exactly one of"),
        ('[model]\nbackend = "sol_recycling"\n[sol_recycling.normalization]\nTnorm = "hot"\n', "Tnorm must be float"),
    ],
)
def test_schema_errors(tmp_path, body, message):
    with pytest.raises(ValueError, match=message):
        load_deck(deck(tmp_path, body))


def test_cli_reports_deck_errors_without_a_traceback(tmp_path):
    path = deck(tmp_path, '[model]\nbackend = "hasegawa_wakatani"\n[grid]\nm = 1\n')
    with pytest.raises(SystemExit, match="unknown"):
        drbx_main(["run", str(path)])


def test_hsx_geometry_table_defaults_to_the_shipped_coils_and_vessel(tmp_path):
    body = '[model]\nbackend = "fci_braginskii"\n[geometry]\nresolution = [16, 16, 16]\ncache_dir = "c"\n'
    geometry = load_deck(deck(tmp_path, body))[1]["geometry"]
    assert geometry.coils_path.name == "coils.hsx" and geometry.vessel_path.name == "vessel_hsx_flare.txt"
    assert geometry.coils_path.is_file() and geometry.vessel_path.is_file()
    assert geometry.cache_dir == tmp_path / "c" and geometry.makegrid_path is None


def test_essos_geometry_is_a_turbulence_geometry_table(tmp_path):
    body = '[model]\nbackend = "stellarator_turbulence"\n[essos]\nnx = 4\nlimiter_rho = 0.4\n[run]\nsteps = 1\ndt = 1e-3\n'
    assert load_deck(deck(tmp_path, body))[1]["essos"].limiter_rho == 0.4


@pytest.mark.slow
def test_hsx_example_deck_builds_geometry_and_runs(tmp_path):
    assert drbx_main(["run", str(INPUTS / "hsx_fci_blob.toml")]) == 0


def test_set_override_and_python_api_match_cli(tmp_path, capsys):
    src = INPUTS / "hasegawa_wakatani.toml"
    base = ["run", str(src), "--quiet", "--set", "run.blocks=1", "--set", "run.steps_per_block=5", "--set", "autodiff.parameter='gradient'"]
    assert drbx_main([*base, "--output-dir", str(tmp_path / "cli")]) == 0
    import drbx

    out = drbx.run(src, output_dir=tmp_path / "api", run={"blocks": 1, "steps_per_block": 5}, autodiff={"parameter": "gradient"})
    cli = json.loads((tmp_path / "cli" / "hasegawa_wakatani_summary.json").read_text())
    assert cli["config"]["run"]["blocks"] == 1 and out["config"]["run"]["steps_per_block"] == 5
    assert out["paths"] and all(Path(p).exists() for p in out["paths"])
    with np.load(tmp_path / "cli" / "hasegawa_wakatani_arrays.npz") as a, np.load(out["paths"][1]) as b:
        assert set(a.files) == set(b.files)
        assert all(np.array_equal(a[k], b[k]) for k in a.files)
    assert cli["results"] == out["results"]


def test_set_rejects_unknown_key_and_bad_syntax(tmp_path):
    src = str(INPUTS / "hasegawa_wakatani.toml")
    with pytest.raises(SystemExit, match="bogus"):
        drbx_main(["run", src, "--set", "run.bogus=1"])
    with pytest.raises(SystemExit, match="table.key=value"):
        drbx_main(["run", src, "--set", "oops"])


def test_run_prints_settings_first_and_absolute_paths_last(tmp_path, capsys, monkeypatch):
    import drbx.deck

    example = INPUTS / "stellarator_turbulence.toml"
    written = [tmp_path / "a_summary.json", tmp_path / "a_arrays.npz"]
    monkeypatch.setattr(drbx.deck, "run_deck", lambda *a, **k: {"paths": [str(p) for p in written]})
    assert drbx_main(["run", str(example), "--output-dir", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"[drbx] run {example.resolve()} (backend stellarator_turbulence)"
    assert len([line for line in lines if line.startswith("[drbx]   rotating_ellipse:") and "shape=" in line]) == 1
    assert "[drbx] budget: run.steps = 4, run.dt = 0.002, run.frame_stride = 2" in lines
    assert f"[drbx]   output.directory overridden by --output-dir {tmp_path.resolve()}" in lines
    assert any(line.startswith("[drbx] jax ") and "device(s)" in line for line in lines)
    assert lines[-3].startswith("[drbx] finished in ") and lines[-3].endswith("; wrote 2 files:")
    assert lines[-2:] == [f"[drbx]   {p}" for p in written] and all(p.is_absolute() for p in written)


def test_run_reports_silence_on_stderr_and_a_failure_with_its_time(tmp_path, capsys, monkeypatch):
    import sys
    import time

    import drbx.cli
    import drbx.deck

    example = str(INPUTS / "stellarator_turbulence.toml")
    monkeypatch.setattr(drbx.cli._Heartbeat, "seconds", 0.2)
    stdout = sys.stdout
    monkeypatch.setattr(drbx.deck, "run_deck", lambda *a, **k: time.sleep(1.0))
    assert drbx_main(["run", example]) == 0
    captured = capsys.readouterr()
    assert "still running" in captured.err and "%" not in captured.err and "still running" not in captured.out
    assert sys.stdout is stdout and captured.out.splitlines()[-1].startswith("[drbx] finished in ")

    def fail(*a, **k):
        raise FloatingPointError("four-field run stopped at step 3")

    monkeypatch.setattr(drbx.deck, "run_deck", fail)
    with pytest.raises(FloatingPointError):
        drbx_main(["run", example])
    assert "[drbx] stopped after" in capsys.readouterr().err and sys.stdout is stdout


def test_backend_that_writes_its_own_files_lists_them(tmp_path, capsys, monkeypatch):
    import types

    import drbx.deck

    history = tmp_path / "blob.npz"
    snapshots = tmp_path / "snaps"
    snapshots.mkdir()
    old = tmp_path / "blob.checkpoint_step000001.npz"
    old.write_bytes(b"0")
    os.utime(old, (0, 0))
    start = time.time()
    for path in (history, snapshots / "blob.snapshot_t1.npz", tmp_path / "blob.failure_step000004.npz",
                 tmp_path / "other.npz"):
        path.write_bytes(b"0")
    config = types.SimpleNamespace(output=history, snapshot_dir=snapshots)
    found = drbx.deck.written_files(config, since=start)
    assert found == sorted(p.resolve() for p in (history, snapshots / "blob.snapshot_t1.npz",
                                                 tmp_path / "blob.failure_step000004.npz"))

    import dataclasses

    backend = dataclasses.replace(BACKENDS["stellarator_turbulence"], run=lambda config, say: found)
    monkeypatch.setitem(BACKENDS, "stellarator_turbulence", backend)
    payload = drbx.deck.run_deck(INPUTS / "stellarator_turbulence.toml", quiet=True)
    assert payload["paths"] == [str(p) for p in found] and payload["backend"] == "stellarator_turbulence"
    monkeypatch.setattr(drbx.deck, "run_deck", lambda *a, **k: payload)
    assert drbx_main(["run", str(INPUTS / "stellarator_turbulence.toml")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[-4].endswith("; wrote 3 files:")
    assert [line.split()[-1] for line in lines[-3:]] == [str(p) for p in found]


@pytest.mark.parametrize("rank, flags", [(0, ["--quiet"]), (1, [])])
def test_quiet_run_adds_no_report_lines(tmp_path, capsys, monkeypatch, rank, flags):
    import drbx.deck

    def run(*args, **kwargs):
        assert kwargs["quiet"]
        return {"paths": [str(tmp_path / "x.json")]}

    monkeypatch.setattr("drbx.cli.initialize_distributed_runtime", lambda: (rank, 2))
    monkeypatch.setattr(drbx.deck, "run_deck", run)
    assert drbx_main(["run", str(INPUTS / "stellarator_turbulence.toml"), *flags]) == 0
    captured = capsys.readouterr()
    assert "[drbx]" not in captured.out + captured.err
