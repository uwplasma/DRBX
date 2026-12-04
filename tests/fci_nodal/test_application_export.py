from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest
from scipy import sparse

from drbx.fci_nodal.geometry_build import parallel_geometry_reader as frames
from drbx.fci_nodal.geometry_build.storage import FrameWriter
from drbx.fci_nodal.operator_build.parallel import application, application_routes as routes
from drbx.fci_nodal.operator_build.parallel import indexed_input


@pytest.mark.parametrize('empty', [False, True])
def test_transpose_windows_preserve_route_order(tmp_path, monkeypatch, empty):
    monkeypatch.setattr(routes, 'SOURCE_WINDOW', 3)
    width = routes.ROW_WINDOW + 1
    begin, end = width, 4*width
    row = np.array([begin, end-1, begin+width, begin, begin+width-1, begin])
    col = np.array([17, 13, 13, 17, 12, 17])
    value = np.array([1e16, 2, 3, -1e16, 5, 1])
    if empty:
        row, col, value = row[:0], col[:0], value[:0]
    for name, values, dtype in [('row', row, np.int64), ('col', col, np.int64),
                                ('value', value, np.float64)]:
        values.astype(dtype).tofile(tmp_path/f'C_{name}.bin')

    with closing(routes.TransposeRows(tmp_path, 'C', begin, end, width)) as transposed:
        for plane in range(begin, end, width):
            for start in range(plane, plane+width, routes.ROW_WINDOW):
                stop = min(start+routes.ROW_WINDOW, plane+width)
                selected = (start <= row) & (row < stop)
                expected = sparse.csr_matrix(
                    (value[selected], (row[selected]-start, col[selected])), shape=(stop-start, end))
                actual = transposed.read(start, stop, end)
                for name in ('data', 'indices', 'indptr'):
                    assert getattr(actual, name).tobytes() == getattr(expected, name).tobytes()
        if not empty:
            monkeypatch.setattr(routes, 'MAX_NNZ', 2)
            with pytest.raises(MemoryError, match='transpose window'):
                transposed.read(begin, begin+routes.ROW_WINDOW, end)


def test_owner_column_indices_preserve_order_duplicates_and_bounds():
    columns = np.array([4, 2, 4, 0], dtype=np.int32)
    np.testing.assert_array_equal(application._owner_column_indices(columns, 5, None), columns)
    halo = np.array([0, 2, 4, 5], dtype=np.int64)
    np.testing.assert_array_equal(application._owner_column_indices(columns, 6, halo), [2, 1, 2, 0])
    for invalid, layout in [(-1, None), (6, None), (1, halo), (6, halo)]:
        with pytest.raises(ValueError, match='Missing owner halo column'):
            application._owner_column_indices(np.array([invalid], dtype=np.int32), 6, layout)


def test_column_requests_exclude_local_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, 'SOURCE_WINDOW', 3)
    matrix = tmp_path/'C'
    matrix.mkdir()
    assert routes.column_requests(tmp_path, matrix, [0, 13], 0) == {}
    assert not (tmp_path/'C_columns.sqlite').exists()

    np.array([9, 6, 2, 11, 7, 0, 11, 2, 3, 8, 4], dtype=np.int32).tofile(matrix/'indices.bin')
    assert routes.column_requests(tmp_path, matrix, [0, 4, 9, 13], 1) == {'0': 3, '2': 2}
    for peer, expected in [(0, [0, 2, 3]), (2, [9, 11])]:
        values = np.load(tmp_path/f'C_request_{peer}.npy', allow_pickle=False)
        assert values.dtype == np.int32
        np.testing.assert_array_equal(values, expected)


def test_indexed_geometry_reuses_container_after_array_eviction(tmp_path, monkeypatch):
    monkeypatch.setattr(indexed_input, 'BYTES', 128)
    monkeypatch.setattr(frames, 'MAX_OPEN_CONTAINERS', 1)
    other = tmp_path/'other'
    other.mkdir()
    index = tmp_path/'parallel_geometry_spans.sqlite'
    handoff = tmp_path/'parallel_geometry_reader.json'
    handoff.write_text(json.dumps(dict(schema=frames.PARALLEL_GEOMETRY_READER_SCHEMA, geometry={
        name: dict(format='drbx.parallel.owner_geometry_containers.v1', array=name,
                   index=str(index), shape=[48, 2], dtype='<f8')
        for name in indexed_input.INPUTS
    })))

    data = np.arange(96, dtype=np.float64).reshape(48, 2)
    with closing(sqlite3.connect(index)) as db:
        db.execute('create table spans(array, lo, hi, ref, key, local_lo)')
        for i, root in enumerate((tmp_path, tmp_path, other)):
            lo, hi = i*16, (i+1)*16
            frame = FrameWriter(root).write(f'batch_{i}', {'faces': data[lo:hi]}, {})['frame']
            db.execute('insert into spans values (?, ?, ?, ?, ?, ?)',
                       ('faces', lo, hi, frames.encode(frame, root), 'faces', 0))
        db.commit()

    original_open = Path.open
    opened = []

    def track_open(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path.name == 'geometry.gds':
            opened.append(stream)
        return stream

    monkeypatch.setattr(Path, 'open', track_open)
    with closing(indexed_input.IndexedInput(handoff)) as reader:
        ids = [17, 0, 17, 2]
        np.testing.assert_array_equal(reader.take('faces', ids), data[ids])
        np.testing.assert_array_equal(reader.take('faces', [3]), data[[3]])
        assert len(opened) == 1
        np.testing.assert_array_equal(reader.take('faces', [33]), data[[33]])
        assert len(opened) == 2 and opened[0].closed
        np.testing.assert_array_equal(reader.take('faces', [17]), data[[17]])
        assert len(opened) == 3 and opened[1].closed
    assert all(stream.closed for stream in opened)
