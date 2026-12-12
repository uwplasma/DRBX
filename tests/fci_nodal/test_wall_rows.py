import multiprocessing
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from drbx.fci_nodal.case import _wall_rows as w

LAUNCHES = 10_000


def test_rows_round_trip_bit_for_bit(tmp_path):
    rows = np.column_stack((np.arange(7.0), np.random.default_rng(0).standard_normal((7, w.WIDTH - 1))))
    w.save_wall_rows(tmp_path, "k", rows)
    loaded = w.load_wall_rows(tmp_path, "k", LAUNCHES)
    assert loaded.dtype == rows.dtype and np.array_equal(loaded, rows) and loaded.tobytes() == rows.tobytes()


def test_missing_stale_or_damaged_files_are_not_used(tmp_path):
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES) is None
    w.save_wall_rows(tmp_path, "other inputs", np.ones((2, w.WIDTH)))
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES) is None
    (tmp_path / w.FILE).write_bytes(b"not a zip")
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES) is None


def test_key_changes_with_every_input():
    base = w.wall_key({"polygon": {"merge_fraction": 0.5}}, {"makegrid": "a"}, "f")
    assert base == w.wall_key({"polygon": {"merge_fraction": 0.5}}, {"makegrid": "a"}, "f")
    assert len({base, w.wall_key({"polygon": {"merge_fraction": 0.6}}, {"makegrid": "a"}, "f"),
                w.wall_key({"polygon": {"merge_fraction": 0.5}}, {"makegrid": "b"}, "f"),
                w.wall_key({"polygon": {"merge_fraction": 0.5}}, {"makegrid": "a"}, "g")}) == 4


def test_blocks_stack_in_order_and_empty_walls_keep_their_width():
    blocks = [np.arange(6.0).reshape(2, 3), np.arange(6.0, 9.0).reshape(1, 3)]
    assert np.array_equal(w.wall_rows(SimpleNamespace(blocks=blocks, shape=(3, 3))), np.arange(9.0).reshape(3, 3))
    assert w.wall_rows(SimpleNamespace(blocks=[], shape=(0, 4))).shape == (0, 4)


def _write(args):
    folder, value = args
    w.save_wall_rows(folder, "k", np.full((1000, w.WIDTH), float(value)))


def test_ranks_writing_at_once_leave_one_whole_file(tmp_path):
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        pool.map(_write, [(tmp_path, value) for value in range(8)])
    rows = w.load_wall_rows(tmp_path, "k", LAUNCHES)
    assert rows.shape == (1000, w.WIDTH) and len(np.unique(rows)) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [w.FILE]


GOOD = np.column_stack((np.arange(4.0), np.ones((4, w.WIDTH - 1))))


def test_truncated_file_is_replayed(tmp_path):
    w.save_wall_rows(tmp_path, "k", GOOD)
    data = (tmp_path / w.FILE).read_bytes()
    (tmp_path / w.FILE).write_bytes(data[:-10])
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES) is None


def test_empty_file_is_replayed(tmp_path):
    (tmp_path / w.FILE).write_bytes(b"")
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES) is None


@pytest.mark.parametrize("rows", [
    np.arange(w.WIDTH, dtype=float),                     # 1-D
    np.ones((3, w.WIDTH - 1)),                           # wrong width
    np.ones((3, w.WIDTH), dtype=np.int64),               # not floating point
    np.full((3, w.WIDTH), np.nan),                       # not finite
    np.column_stack((np.full(3, -1.0), np.ones((3, w.WIDTH - 1)))),   # negative launch
    np.column_stack((np.full(3, 0.5), np.ones((3, w.WIDTH - 1)))),    # fractional launch
    np.column_stack((np.full(3, float(LAUNCHES)), np.ones((3, w.WIDTH - 1)))),  # launch beyond the planes
])
def test_matching_key_with_malformed_rows_is_replayed(tmp_path, rows):
    np.savez(tmp_path / w.FILE, key=np.asarray("k"), rows=rows)
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES) is None


def test_two_writers_of_one_process_meet_after_writing(tmp_path, monkeypatch):
    barrier, savez = threading.Barrier(2), np.savez

    def savez_then_wait(*args, **kwargs):
        savez(*args, **kwargs)
        barrier.wait(timeout=30)

    monkeypatch.setattr(w.np, "savez", savez_then_wait)
    errors = []

    def write(value):
        try:
            w.save_wall_rows(tmp_path, "k", np.column_stack((np.full(5, value), np.ones((5, w.WIDTH - 1)))))
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=write, args=(float(v),)) for v in (1, 2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    monkeypatch.setattr(w.np, "savez", savez)
    assert w.load_wall_rows(tmp_path, "k", LAUNCHES)[0, 0] in (1.0, 2.0)
    assert sorted(p.name for p in tmp_path.iterdir()) == [w.FILE]


def test_read_only_case_warns_and_keeps_no_partial_file(tmp_path):
    tmp_path.chmod(0o500)
    try:
        with pytest.warns(RuntimeWarning, match="later runs will replay"):
            w.try_save_wall_rows(tmp_path, "k", GOOD)
        assert list(tmp_path.iterdir()) == []
    finally:
        tmp_path.chmod(0o700)


def test_failed_write_removes_its_temporary_file(tmp_path, monkeypatch):
    monkeypatch.setattr(w.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(OSError):
        w.save_wall_rows(tmp_path, "k", GOOD)
    assert list(tmp_path.iterdir()) == []
