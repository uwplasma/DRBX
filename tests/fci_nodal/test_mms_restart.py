import json
import os
from pathlib import Path

import numpy as np
import pytest

from drbx.fci_nodal.mms.restart import Checkpoint


@pytest.fixture
def snapshot():
    state = np.array([[1., -0., np.nextafter(1., 2.), 0.5, -4., 7.]], dtype=np.float64)
    progress = dict(time=.005, cache_time=np.nextafter(.005, 0.).item(), steps=1,
                    bounds=dict(dt=.001, positivity_bound=dict(minimum=.002, components=[-0., .1])),
                    stages=[[dict(ampere=dict(iterations=7, residual=-0.))]],
                    targets=[dict(time=.005, steps=1, partials=[dict(all=[1, .125, [0.], [0.]])])],
                    seconds=[.456789123456789])
    return state, progress


def test_checkpoint_exact_round_trip(tmp_path, snapshot):
    state, progress = snapshot
    identity = dict(options={"wall_law": "floating_wall"}, threads="2")
    Checkpoint(tmp_path, identity).save(state, progress)
    restored, saved = Checkpoint(tmp_path, identity).load()
    assert restored.dtype == state.dtype and restored.shape == state.shape
    assert restored.tobytes() == state.tobytes()
    assert json.dumps(saved, sort_keys=True) == json.dumps(progress, sort_keys=True)


def test_torn_generation_keeps_previous_commit(tmp_path, snapshot, monkeypatch):
    state, progress = snapshot
    checkpoint = Checkpoint(tmp_path, {})
    checkpoint.save(state, progress)
    replace = Path.replace

    def interrupt(path, destination):
        if path.name == "manifest.pending.json":
            raise InterruptedError("interrupted before checkpoint publication")
        return replace(path, destination)

    # Reuse the first slot so its old manifest must have been invalidated.
    checkpoint.save(state+1, dict(progress, steps=2))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            checkpoint.save(state+2, dict(progress, steps=3))
    saved, meta = Checkpoint(tmp_path, {}).load()
    assert meta["steps"] == 2
    assert saved.tobytes() == (state+1).tobytes()


def test_checkpoint_mismatch_and_corruption(tmp_path, snapshot, capsys):
    Checkpoint(tmp_path, dict(threads="2")).save(*snapshot)
    assert Checkpoint(tmp_path, dict(threads="3")).load() is None
    assert capsys.readouterr().out.splitlines() == [
        "MMS checkpoint identity differs: threads; starting from time zero"]
    (tmp_path/"slot-0/owner0000.npy").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="file hash differs"):
        Checkpoint(tmp_path, dict(threads="3")).load()


def test_segment_controls_do_not_change_run_identity(tmp_path, monkeypatch):
    from drbx.fci_nodal.case import case as driver
    from drbx.fci_nodal.case.storage import CaseWriter
    from drbx.fci_nodal.options import RuntimeOptions

    with CaseWriter(tmp_path/"case.nc", {"owners":1}):
        pass
    invocations = []
    monkeypatch.setattr(driver, "_execute", lambda name, options, out, inputs, settings:
                        invocations.append((options["checkpoint"],out)))
    settings = dict(runtime=RuntimeOptions(), wall_law="floating_wall", field_profile="wall_flat_temperature")
    for limit in (2, 4):
        driver.run_mms(tmp_path, dict(settings,segment_steps=limit), reference=object())
    assert invocations[0][0]["options"] == invocations[1][0]["options"]
    assert invocations[0][0]["case_id"] == invocations[1][0]["case_id"]
    assert invocations[0][1] == invocations[1][1]


def test_damaged_newest_slot_falls_back_to_older(tmp_path, snapshot, capsys):
    state, progress = snapshot
    checkpoint = Checkpoint(tmp_path, {})
    checkpoint.save(state, progress)
    checkpoint.save(state+1, dict(progress, steps=2))
    (tmp_path/"slot-1/owner0000.npy").write_bytes(b"damaged")
    resumed = Checkpoint(tmp_path, {})
    saved, meta = resumed.load()
    assert saved.tobytes() == state.tobytes() and meta["steps"] == 1
    assert "file hash differs" in capsys.readouterr().out
    # The next save overwrites the damaged slot.
    resumed.save(state+2, dict(progress, steps=3))
    assert Checkpoint(tmp_path, {}).load()[1]["steps"] == 3


def test_checkpoint_files_reach_disk_before_publication(tmp_path, snapshot, monkeypatch):
    events, fsync, replace = [], os.fsync, Path.replace

    def synced(descriptor):
        events.append("fsync")
        fsync(descriptor)

    def renamed(path, target):
        events.append(path.name)
        return replace(path, target)

    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(Path, "replace", renamed)
    Checkpoint(tmp_path, {}).save(*snapshot)
    assert events == ["fsync", "fsync", "fsync", "manifest.pending.json"]


def test_worker_failure_is_one_error(tmp_path):
    from drbx.fci_nodal.case import case as driver

    with pytest.raises(ValueError, match="Stage missing failed with exit status 1"):
        driver._execute("missing", {}, tmp_path, {}, {})


@pytest.mark.parametrize("corrupted_slot", [0, 1])
@pytest.mark.parametrize("contents", ['{"generation":', '{"generation": null, "schema": 1, "files": {}}'])
def test_unreadable_manifest_preserves_other_slot(tmp_path, snapshot, capsys, corrupted_slot, contents):
    state, progress = snapshot
    checkpoint = Checkpoint(tmp_path, {})
    checkpoint.save(state, progress)
    checkpoint.save(state+1, dict(progress, steps=2))
    (tmp_path/f"slot-{corrupted_slot}/manifest.json").write_text(contents)

    resumed = Checkpoint(tmp_path, {})
    saved, meta = resumed.load()
    good_slot = 1 - corrupted_slot
    np.testing.assert_array_equal(saved, state + good_slot)
    assert meta["steps"] == 1 + good_slot
    assert "manifest is unreadable" in capsys.readouterr().out
    resumed.save(state+2, dict(progress, steps=3))
    assert Checkpoint(tmp_path, {}).load()[1]["steps"] == 3


def test_newest_valid_incompatible_checkpoint_takes_precedence(tmp_path, snapshot, capsys):
    state, progress = snapshot
    checkpoint = Checkpoint(tmp_path, dict(threads=2))
    checkpoint.save(state, progress)
    newer = Checkpoint(tmp_path, dict(threads=2))
    newer.load()
    newer.identity = {"threads": 3}
    newer.save(state+1, dict(progress, steps=2))
    assert Checkpoint(tmp_path, dict(threads=2)).load() is None
    assert "identity differs: threads" in capsys.readouterr().out

    path = tmp_path/"slot-1/manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps(dict(manifest, schema=2)))
    with pytest.raises(ValueError, match="Unsupported MMS checkpoint schema"):
        Checkpoint(tmp_path, dict(threads=2)).load()
