"""Rebuild an N16 case from its original inputs and check every logical array."""
import pytest

from drbx.fci_nodal.case import build_case
from drbx.fci_nodal.case.storage import CaseReader
from tests.fci_nodal.support.cold_case import reference_deck


@pytest.mark.rebuild_case
def test_cold_rebuild_matches_reference(tmp_path):
    case, options = reference_deck()
    with CaseReader(case/"case.nc") as expected:
        expected_id = expected.verify_all()
    with CaseReader(build_case(options, tmp_path)) as current:
        assert current.verify_all() == expected_id
    files = [p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()]
    assert all(str(p) == "case.nc" or (p.parts[0] == "tracing" and
               (p.name == "calls.journal" or p.suffix == ".gds")) for p in files)
