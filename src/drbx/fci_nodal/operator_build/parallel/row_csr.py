"""Sorted canonical sparse rows, stored in bounded, independently placed windows."""
import jax
import numpy as np
from scipy import sparse

from ...build_mesh import current_mesh


class RowCSR:
    def __init__(self, shape, device_windows, dtype=np.float64):
        self.shape = tuple(map(int, shape))
        self.dtype = np.dtype(dtype)
        self._blocks = []
        self.nnz = 0
        self.nbytes = 0
        end = 0
        mesh = current_mesh()
        for i, (start, stop, ptr, indices, data) in enumerate(device_windows):
            start, stop = int(start), int(stop)
            if (start != end or stop <= start or len(ptr) != stop - start + 1
                    or len(indices) != len(data) or np.dtype(data.dtype) != self.dtype):
                raise ValueError("Invalid contiguous sparse row window")
            if mesh is not None:
                device = mesh.devices.flat[i % mesh.size]
                ptr, indices, data = (x if isinstance(x, jax.Array) else jax.device_put(x, device)
                                      for x in (ptr, indices, data))
            self._blocks.append((start, stop, ptr, indices, data))
            self.nnz += len(data)
            self.nbytes += ptr.nbytes + indices.nbytes + data.nbytes
            end = stop
        if end != self.shape[0]:
            raise ValueError("Missing sparse row windows")

    def device_windows(self):
        yield from self._blocks

    @classmethod
    def from_blocks(cls, columns, blocks):
        """Keep each existing CSR as one row window, including empty-valued rows."""
        windows = []
        start = 0
        for block in blocks:
            if block.shape[1] != columns:
                raise ValueError("Inconsistent canonical column count")
            if block.shape[0] == 0:
                continue
            block.sum_duplicates()
            block.sort_indices()
            end = start + block.shape[0]
            windows.append((start, end, block.indptr, block.indices, block.data))
            start = end
        return cls((start, columns), windows)

    def windows(self):
        for start, stop, ptr, indices, data in self._blocks:
            yield start, stop, sparse.csr_matrix(
                (np.asarray(data), np.asarray(indices), np.asarray(ptr)),
                shape=(stop - start, self.shape[1]))

    def slice_rows(self, lo, hi):
        if not 0 <= lo <= hi <= self.shape[0]:
            raise IndexError((lo, hi))
        blocks = []
        for start, stop, ptr, indices, data in self._blocks:
            a, b = max(lo, start), min(hi, stop)
            if a >= b:
                continue
            local = np.asarray(ptr[a-start:b-start+1])
            first, last = int(local[0]), int(local[-1])
            blocks.append(sparse.csr_matrix(
                (np.asarray(data[first:last]), np.asarray(indices[first:last]), local - first),
                shape=(b-a, self.shape[1])))
        if not blocks:
            return sparse.csr_matrix((hi-lo, self.shape[1]), dtype=self.dtype)
        return blocks[0] if len(blocks) == 1 else sparse.vstack(blocks, format="csr")
