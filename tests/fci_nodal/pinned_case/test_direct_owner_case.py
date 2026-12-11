"""Compare the addressable two-process path with a two-device local run."""
from dataclasses import replace
import numpy as np
import pytest

from drbx.fci_nodal.case import build_case, run_mms
from tests.fci_nodal.support.cold_case import reference_deck
from tests.fci_nodal.support.identity import owner_rows


@pytest.mark.pinned_case
def test_two_rank_endpoint_matches_local(tmp_path):
    _, options = reference_deck()
    options = replace(options, owners=2, runtime=replace(options.runtime,owner_count=2,cpu_device_count=2),
                      parallel=replace(options.parallel,owners=2))
    build_case(options, tmp_path)
    params = dict(runtime=options.runtime, wall_law="floating_wall", field_profile="wall_flat_temperature",
                  max_steps=3, capture_static_rhs=True)
    local = run_mms(tmp_path, params, build_options=options)
    ranked = run_mms(tmp_path, dict(params,launch_mode="per_owner"), build_options=options)
    a, b = owner_rows(local["owner_state"]), owner_rows(ranked["owner_state"])
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-13)
