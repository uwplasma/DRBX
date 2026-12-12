from netCDF4 import Dataset
import numpy as np
import pytest

from drbx.fci_nodal.case.storage import CaseReader, CaseWriter


@pytest.mark.parametrize("version", [1, 2, 3])
def test_previous_case_requires_a_fresh_build(tmp_path, monkeypatch, version):
    from drbx.fci_nodal.case import storage

    path = tmp_path / "case.nc"
    with monkeypatch.context() as previous:
        previous.setattr(storage, "SCHEMA", f"drbx.fci_nodal.case.v{version}")
        with CaseWriter(path) as writer:
            writer.write("value", 1)
    with pytest.raises(ValueError, match="Run drbx build"):
        CaseReader(path)


def test_publication_and_verification(tmp_path):
    path = tmp_path / "case.nc"
    with CaseWriter(path, {"nfp":4}) as writer:
        writer.write_chunks("owners/0/mass", (4,), "f8", ([1, 2], [3, 4]))
        writer.alias("shared/mass", "owners/0/mass")
        writer.write("owners/1/mass", np.empty((0, 3)))
        writer.write("shared/enabled", True)
    assert list(tmp_path.iterdir()) == [path]
    with CaseReader(path) as reader:
        assert reader.verify_all() == writer.case_id
        assert reader.metadata == {"nfp":4}
        assert reader.group("owners") == ["0", "1"]
        np.testing.assert_array_equal(reader.read("shared/mass"), [1, 2, 3, 4])
        assert reader.read("shared/enabled").dtype == np.bool_
        assert reader.read("owners/1/mass").shape == (0, 3)
    with Dataset(path, "a") as nc:
        nc["owners/0/mass"][1] = 8
    with CaseReader(path) as reader:
        assert reader.read("shared/enabled")
        with pytest.raises(ValueError, match="checksum"):
            reader.read("shared/mass")
        with pytest.raises(ValueError, match="checksum"):
            reader.verify_all()


def test_interrupted_replacement_preserves_published_case(tmp_path):
    path = tmp_path / "case.nc"
    with CaseWriter(path) as writer:
        writer.write("value", 1)
    with pytest.raises(ValueError, match="Incomplete"):
        with CaseWriter(path) as replacement:
            replacement.write_chunks("values", (2,), "i4", ([4],))
    assert list(tmp_path.iterdir()) == [path]
    with CaseReader(path) as reader:
        assert reader.read("value") == 1
        assert reader.case_id == writer.case_id


def test_column_shards_preserve_disk_order(tmp_path):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    devices = jax.local_devices()[:2]
    if len(devices) < 2:
        pytest.skip("requires two local devices")
    mesh = Mesh(np.asarray(devices), ("columns",))
    data = np.arange(1025 * 2048, dtype=np.int32).reshape(1025, 2048)
    array = jax.device_put(data, NamedSharding(mesh, PartitionSpec(None, "columns")))
    path = tmp_path / "case.nc"
    with CaseWriter(path) as writer:
        writer.write("columns", array)
    with CaseReader(path) as reader:
        reader.verify_all()
        np.testing.assert_array_equal(reader.read("columns"), data)


def test_owner_checksums_cover_non_mass_arrays(tmp_path):
    path = tmp_path / "case.nc"
    with CaseWriter(path) as writer:
        for owner in range(2):
            writer.write(f"owners/{owner:04d}/mass/parallel", [1., 2.])
            writer.write(f"owners/{owner:04d}/layout/hit_ids", [0, 1])
    with Dataset(path, "a") as nc:
        nc["owners/0001/layout/hit_ids"][1] = 8
    with CaseReader(path) as reader:
        assert reader.case_id == writer.case_id
        np.testing.assert_array_equal(reader.read("owners/0000/layout/hit_ids"), [0, 1])
        np.testing.assert_array_equal(reader.read("owners/0001/mass/parallel"), [1., 2.])
        with pytest.raises(ValueError, match="checksum.*layout/hit_ids"):
            reader.read("owners/0001/layout/hit_ids")


def test_wall_geometry_reads_only_the_requested_owner_in_hit_order(tmp_path):
    from drbx.fci_nodal.case.reference import wall_geometry
    from drbx.fci_nodal.operators.parallel.case_sparse import path

    points = np.arange(9).reshape(3, 3) / 11
    launches = np.array([19, 16, 19], np.int32)
    metadata = dict(hit_counts=[7, 3, 0], owner_plane_offsets=[0, 4, 8, 12], nodes_per_plane=4)
    with CaseWriter(tmp_path / "case.nc", metadata) as writer:
        # Owner zero is deliberately absent, as on a rank that cannot read its rows.
        for owner, count in ((1, 3), (2, 0)):
            writer.write(path(owner, "parallel/wall_hits/points"), points[:count])
            writer.write(path(owner, "parallel/wall_hits/launch_nodes"), launches[:count])
    with CaseReader(tmp_path / "case.nc") as reader:
        for owner, count in ((1, 3), (2, 0)):
            hits, nodes = wall_geometry(reader, owner)
            np.testing.assert_array_equal(hits, points[:count])
            np.testing.assert_array_equal(nodes, launches[:count])
