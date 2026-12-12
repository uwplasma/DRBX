"""MMS reads the published wall geometry under the same checks as its operators."""
import numpy as np
import pytest
from netCDF4 import Dataset

from drbx.fci_nodal.case.reference import wall_geometry
from drbx.fci_nodal.case.storage import CaseReader, CaseWriter
from drbx.fci_nodal.operators.parallel.case_sparse import path


def _write_case(file, points, launches):
    metadata = dict(hit_counts=[0, 1], owner_plane_offsets=[0, 2, 4], nodes_per_plane=4)
    with CaseWriter(file, metadata) as writer:
        writer.write(path(1, "parallel/wall_hits/points"), points)
        writer.write(path(1, "parallel/wall_hits/launch_nodes"), launches)


@pytest.mark.parametrize("points, launches, error", [
    ([[1., 2.]], [8], "hit count"),
    ([[1., 2., 3.]], [8, 9], "hit count"),
    ([[1., np.nan, 3.]], [8], "finite"),
    ([[1, 2, 3]], [8], "finite"),
    ([[1., 2., 3.]], [8.5], "integer"),
    ([[1., 2., 3.]], [7], "addressable owner"),
    ([[1., 2., 3.]], [16], "addressable owner"),
])
def test_malformed_wall_geometry_is_rejected(tmp_path, points, launches, error):
    file = tmp_path / "case.nc"
    _write_case(file, points, launches)
    with CaseReader(file) as reader, pytest.raises(ValueError, match=error):
        wall_geometry(reader, 1)


def test_damaged_wall_geometry_fails_without_replaying(tmp_path):
    file = tmp_path / "case.nc"
    _write_case(file, [[1., 2., 3.]], [8])
    with Dataset(file, "a") as nc:
        nc[path(1, "parallel/wall_hits/points")][0, 1] = 4.
    with CaseReader(file) as reader, pytest.raises(ValueError, match="checksum"):
        wall_geometry(reader, 1)
    assert list(tmp_path.iterdir()) == [file]
