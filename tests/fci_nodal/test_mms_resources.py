import json
from types import SimpleNamespace

import numpy as np
import pytest

from drbx.fci_nodal.case import _rank_launch, case
from drbx.runtime import _mms_resources as resources
from drbx.fci_nodal.case.storage import CaseWriter
from drbx.fci_nodal.options import RuntimeOptions


@pytest.mark.parametrize("platform, prefix, ranked", [("cpu", "cpu", True), ("gpu", "gpu:1", False)])
def test_mms_resource_line_reports_actual_placement(monkeypatch, capsys, platform, prefix, ranked):
    mesh = SimpleNamespace(devices=np.array([SimpleNamespace(platform=platform, id=1)]))
    monkeypatch.setenv("NPROC", "6")
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda _: {0, 1, 4, 5}, raising=False)
    resources.emit_mms_resources(mesh, 1, "override", ranked=ranked)
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err.splitlines() == [
        f"MMS resources {prefix} (override), owners=1, JAX devices=1, configured native threads=6, "
        f"{'rank 0 ' if ranked else ''}affinity=4 CPUs. "
        "Override with --set mms.device=... or --set fci_nodal.threads=..."
    ]


def test_rank_progress_relay_writes_the_resource_line_once_on_stderr(tmp_path, capsys):
    log = tmp_path / "rank0000.log"
    text = "MMS resources cpu (auto, ranked launch), owners=2"
    with _rank_launch._rank_progress(tmp_path):
        log.write_text("rank diagnostic\nMMS operators ready\n" + text + "\nMMS step 1: t=0, dt=1e-05\n")
        print(json.dumps({"rank": 0, "state": "ready"}))
    output = capsys.readouterr()
    assert output.err.splitlines() == [text]
    assert "MMS resources" not in output.out
    assert output.out.splitlines() == [json.dumps({"rank": 0, "state": "ready"}), "MMS operators ready",
                                       "MMS step 1: t=0, dt=1e-05"]


def test_startup_description_does_not_change_mms_checkpoint_identity(tmp_path, monkeypatch):
    with CaseWriter(tmp_path / "case.nc", dict(owners=1)) as writer:
        writer.write("grid/owner_plane_offsets", np.array([0, 16]))
    starts = []

    def execute(name, options, out, inputs, settings):
        starts.append((out, options["checkpoint"]["options"], inputs["device_selection"]))
        return {}

    monkeypatch.setattr(case, "_execute", execute)
    opts = {"runtime": RuntimeOptions()}
    case.run_mms(tmp_path, opts, reference=object())
    case.run_mms(tmp_path, dict(opts, device_selection="override"), reference=object())
    assert starts[0][:2] == starts[1][:2]
    assert [start[2] for start in starts] == [None, "override"]
