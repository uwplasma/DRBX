"""Opt-in regressions against historical checkpoints paused by the actual CLI."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from drbx.fci_nodal.case import _receipts
from drbx.fci_nodal.mms.restart import Checkpoint


def _require_path(env):
    if not (value := os.environ.get(env)):
        pytest.skip(f"Set {env} to run the historical checkpoint regression")
    return Path(value).resolve(strict=True)


def _latest(checkpoint):
    manifests = [
        (json.loads(path.read_text()), path)
        for path in checkpoint.glob("slot-*/manifest.json")
    ]
    _, path = max(manifests, key=lambda entry: entry[0]["generation"])
    return path, json.loads(path.with_name("progress.json").read_text())


@pytest.mark.pinned_case
@pytest.mark.parametrize("upgrade", ["REPORTING", "CPU_TRIM"])
def test_upgrade_resumes_known_parent(upgrade, tmp_path, monkeypatch, capsys):
    # Use an isolated, single-owner run paused at step two on the parent revision.
    case = _require_path(f"DRBX_{upgrade}_PARENT_CASE")
    deck = _require_path("DRBX_FCI_NODAL_REFERENCE_DECK")
    uninterrupted = _require_path(f"DRBX_{upgrade}_UNINTERRUPTED_RUN")
    (checkpoint,) = (case / "mms_run").glob("*/checkpoint")
    parent_manifest, parent = _latest(checkpoint)
    assert parent["steps"] == 2 and parent["time"] > 0
    _receipts.verify_code("mms_run", parent)

    # Keep the original, genuinely paused artifact intact for the positive CLI run.
    wrong = tmp_path / "unknown-code"
    shutil.copytree(checkpoint, wrong)
    manifest, modified = _latest(wrong)
    modified["code_files"]["options.py"] = "0" * 64
    modified["code_sha256"] = _receipts.code_identity(modified["code_files"])
    progress = manifest.with_name("progress.json")
    _receipts.write_json(progress, modified)
    receipt = json.loads(manifest.read_text())
    receipt["files"]["progress.json"] = _receipts.digest(progress)
    _receipts.write_json(manifest, receipt)
    assert Checkpoint(wrong, parent["identity"]).load() is None

    changed = dict(parent["identity"], options=dict(parent["identity"]["options"], wall_law="conducting_wall"))
    assert Checkpoint(checkpoint, changed).load() is None
    assert capsys.readouterr().out.splitlines() == [
        "MMS checkpoint identity differs: code; starting from time zero",
        "MMS checkpoint identity differs: options; starting from time zero",
    ]

    # A code file absent from the saved subset must still match the exact child tree.
    root_copy = tmp_path / "backend"
    shutil.copytree(_receipts.BACKEND_ROOT, root_copy)
    unrelated = next(p for p in sorted(root_copy.rglob("*.py"))
                     if p.relative_to(root_copy).as_posix() not in parent["code_files"])
    unrelated.write_text(unrelated.read_text() + "\n# Simulated unrelated source edit\n")
    with monkeypatch.context() as patch:
        patch.setattr(_receipts, "BACKEND_ROOT", root_copy)
        with pytest.raises(ValueError, match="code identity changed"):
            _receipts.verify_code("mms_run", parent)

    env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    command = [sys.executable, "-B", "-m", "drbx", "run", str(deck),
               "--set", f"fci_nodal.case_dir={case}"]
    cli = subprocess.run(command, env=env, capture_output=True, text=True, timeout=480)
    assert cli.returncode == 0, cli.stdout + cli.stderr
    assert "starting from time zero" not in cli.stdout
    assert "advanced 6 MMS steps" in cli.stdout and "MMS resources" not in cli.stdout
    resources = [line for line in cli.stderr.splitlines() if line.startswith("MMS resources ")]
    assert len(resources) == 1 and "configured native threads=2" in resources[0]

    assert list((case / "mms_run").glob("*/checkpoint")) == [checkpoint]
    newest, current = _latest(checkpoint)
    assert current["steps"] == 6 and current["time"] > parent["time"]
    assert current["seconds"][:2] == parent["seconds"]
    assert current["stages"][:2] == parent["stages"]
    assert current["identity"] == parent["identity"]
    assert current["code_sha256"] != parent["code_sha256"]
    assert not newest.samefile(parent_manifest)

    output = checkpoint.parent
    assert json.loads((output / "result.json").read_text()) == json.loads((uninterrupted / "result.json").read_text())
    for path in ("node_ids.npy", "nodal_state.npy"):
        args = [np.load(d / "owners/owner0000" / path, allow_pickle=False)
                for d in (output, uninterrupted)]
        assert args[0].tobytes() == args[1].tobytes()
    with np.load(output / "owners/owner0000/static_rhs.npz", allow_pickle=False) as resumed:
        with np.load(uninterrupted / "owners/owner0000/static_rhs.npz", allow_pickle=False) as stock:
            assert set(resumed.files) == set(stock.files)
            assert all(resumed[k].tobytes() == stock[k].tobytes() for k in resumed.files)

    print(json.dumps(dict(parent_manifest=str(parent_manifest), child_manifest=str(newest),
        old_time=parent["time"], final_time=current["time"], prior_step_timings_preserved=True,
        scientific_identity_equal=True, result_json_equal=True, owner_arrays_bitwise=True)))
    print(cli.stdout, end="")
    print(cli.stderr, end="", file=sys.stderr)
