"""Single-device face products using batches of records with identical nodal support."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


_TILE = 32


@dataclass(frozen=True)
class FaceStencils:
    # Each block contains node indices, interpolation weights and canonical face IDs.
    blocks: tuple
    inverse: jax.Array
    rows: int
    cols: int

    def __matmul__(self, values):
        if values.shape[0] != self.cols:
            raise ValueError("Expected one value per node")
        fields = values.reshape(self.cols, -1)
        parts = [(weights @ fields[nodes]).reshape(-1, fields.shape[1])
                 for nodes, weights, _ in self.blocks]
        return jnp.concatenate(parts)[self.inverse].reshape((self.rows,) + values.shape[1:])

    def transpose_apply(self, values):
        if values.shape[0] != self.rows:
            raise ValueError("Expected one value per face")
        fields = values.reshape(self.rows, -1)
        out = jnp.zeros((self.cols, fields.shape[1]), jnp.result_type(fields, self.blocks[0][1]))
        for nodes, weights, faces in self.blocks:
            partial = weights.swapaxes(1, 2) @ fields[faces]
            out = out.at[nodes.ravel()].add(partial.reshape(-1, fields.shape[1]))
        return out.reshape((self.cols,) + values.shape[1:])


jax.tree_util.register_dataclass(FaceStencils, data_fields=["blocks", "inverse"], meta_fields=["rows", "cols"])


def pack_wall_stencils(matrix, device):
    """Group repeated ordered trace supports without expanding the node index table."""
    if not matrix.nnz:
        return None
    patterns = {}
    codes = np.empty(matrix.shape[0], dtype=np.int32)
    ptr = matrix.indptr
    for i, (a, b) in enumerate(zip(ptr[:-1], ptr[1:])):
        key = matrix.indices[a:b].astype(np.int32, copy=False).tobytes()
        codes[i] = patterns.setdefault(key, len(patterns))
    offsets = np.cumsum([0] + [len(key) // 4 for key in patterns], dtype=np.int64)
    indices = np.frombuffer(b"".join(patterns), dtype=np.int32)
    return pack_face_stencils((offsets, indices), codes, matrix.data, *matrix.shape, device)


def pack_face_stencils(stencils, codes, data, rows, cols, device):
    """Pack canonical rows on one device when comparable to expanded CSR storage.

    Keep sparse rows for irregular supports that would require many separate
    multiplications or excessive padding. Zero-weight padding reuses a real
    face of the same support and never contributes to the transpose.
    """
    ptr, template = stencils
    if not len(codes):
        return None
    if len(codes) != rows:
        raise ValueError("Face row count differs from the saved layout")
    widths = np.diff(ptr)
    counts = np.bincount(codes, minlength=len(widths))
    used_widths = np.unique(widths[counts > 0])
    if len(used_widths) > 8 or used_widths[0] == 0:
        return None
    tiles = (counts + _TILE - 1) // _TILE
    if _TILE * tiles.sum() > np.iinfo(np.int32).max:
        return None
    if _TILE * (tiles @ widths.astype(np.int64)) > 2 * len(data):
        return None
    offsets = np.empty(rows + 1, dtype=np.int64)
    offsets[0] = 0
    row_widths = widths[codes]
    np.cumsum(row_widths, out=offsets[1:])
    if offsets[-1] != len(data):
        raise ValueError("Face weights differ from the saved stencil widths")

    inverse = np.empty(rows, dtype=np.int32)
    blocks = []
    base = 0
    for width in used_widths:
        group = np.flatnonzero(row_widths == width).astype(np.int32)
        group = group[np.argsort(codes[group], kind="stable")]
        support, starts, lengths = np.unique(codes[group], return_index=True, return_counts=True)
        repeats = tiles[support]
        support_ids = np.repeat(support, repeats)
        group_start = np.repeat(starts, repeats)
        group_end = np.repeat(starts + lengths, repeats)
        tile_id = np.arange(len(support_ids)) - np.repeat(np.cumsum(repeats) - repeats, repeats)
        positions = (group_start + _TILE * tile_id)[:, None] + np.arange(_TILE)
        valid = positions < group_end[:, None]
        faces = group[np.minimum(positions, group_end[:, None] - 1)]
        column = np.arange(width)
        nodes = template[ptr[support_ids, None] + column]
        if nodes.min() < 0 or nodes.max() >= cols:
            raise ValueError("Face stencil contains a node outside the owner layout")
        weights = np.empty((*faces.shape, width), dtype=data.dtype)
        # Bound the temporary expanded index array independently of case size.
        for first in range(0, len(faces), 1024):
            sl = slice(first, first + 1024)
            values = data[offsets[faces[sl]][:, :, None] + column]
            weights[sl] = np.where(valid[sl, :, None], values, 0)
        inverse[faces[valid]] = base + np.flatnonzero(valid)
        base += faces.size
        blocks.append(tuple(jax.device_put(a, device) for a in (nodes, weights, faces)))
    return FaceStencils(tuple(blocks), jax.device_put(inverse, device), rows, cols)
