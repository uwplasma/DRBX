import json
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
