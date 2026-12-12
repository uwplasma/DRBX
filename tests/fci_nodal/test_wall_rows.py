import multiprocessing
from types import SimpleNamespace

import numpy as np

from drbx.fci_nodal.case import _wall_rows as w


def test_rows_round_trip_bit_for_bit(tmp_path):
    rows = np.random.default_rng(0).standard_normal((7, 5))
    w.save_wall_rows(tmp_path, "k", rows)
    loaded = w.load_wall_rows(tmp_path, "k")
    assert loaded.dtype == rows.dtype and np.array_equal(loaded, rows) and loaded.tobytes() == rows.tobytes()


def test_missing_stale_or_damaged_files_are_not_used(tmp_path):
    assert w.load_wall_rows(tmp_path, "k") is None
    w.save_wall_rows(tmp_path, "other inputs", np.ones((2, 3)))
    assert w.load_wall_rows(tmp_path, "k") is None
    (tmp_path / w.FILE).write_bytes(b"not a zip")
    assert w.load_wall_rows(tmp_path, "k") is None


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
    w.save_wall_rows(folder, "k", np.full((1000, 8), float(value)))


def test_ranks_writing_at_once_leave_one_whole_file(tmp_path):
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        pool.map(_write, [(tmp_path, value) for value in range(8)])
    rows = w.load_wall_rows(tmp_path, "k")
    assert rows.shape == (1000, 8) and len(np.unique(rows)) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [w.FILE]
