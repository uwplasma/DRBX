"""Advance both wall laws using the packaged runtime and a pinned case."""
import pytest
import numpy as np

from drbx.fci_nodal.case import run_mms
from tests.fci_nodal.support.cold_case import reference_deck


@pytest.mark.pinned_case
@pytest.mark.parametrize("law", ["floating_wall", "conducting_wall"])
def test_owner_case_step(tmp_path, law):
    case, options = reference_deck()
    (tmp_path/"case.nc").symlink_to(case/"case.nc")
    (tmp_path/"tracing").symlink_to(case/"tracing", target_is_directory=True)
    result = run_mms(tmp_path, dict(runtime=options.runtime, wall_law=law,
                    field_profile="wall_flat_temperature", max_steps=1, stop_after_first=True,
                    capture_static_rhs=True), build_options=options)
    assert result["steps"] == 1 and result["time"] > 0
    ids = []
    for shard in sorted(result["owner_state"].glob("owner*")):
        ids.extend(np.load(shard/"node_ids.npy"))
        state = np.load(shard/"nodal_state.npy")
        assert np.isfinite(state).all() and (state[:, :3] > 0.).all()
        with np.load(shard/"static_rhs.npz") as rhs:
            assert all(np.isfinite(x).all() for x in rhs.values())
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(ids)))
