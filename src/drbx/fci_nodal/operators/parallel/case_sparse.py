"""Compact canonical sparse rows and the addressable halo routes used to apply them."""
from dataclasses import dataclass
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse

from .owner_routes import owner_array
from .owner_sparse import HaloCSR, LocalCSR


def path(owner, name):
    return f"owners/{owner:04d}/{name}"


def padded(value, capacity, fill=0):
    value = np.asarray(value)
    if len(value) == capacity:
        return value
    result = np.full((capacity, *value.shape[1:]), fill, dtype=value.dtype)
    result[:len(value)] = value
    return result


def write_ids(writer, key, ids):
    if isinstance(ids, range) and ids.step == 1:
        start, count = ids.start if len(ids) else 0, len(ids)
        contiguous = True
    else:
        if not hasattr(ids, "shape"):
            ids = np.asarray(ids)
        if len(ids.shape) != 1 or ids.dtype.kind not in "iu":
            raise ValueError(f"Expected a one-dimensional integer layout for {key}")
        from ...case.storage import _array_chunks

        count = len(ids)
        start = int(ids[0]) if count else 0
        contiguous = count < 2 or int(ids[-1]) - start == count - 1
        if contiguous and count > 1:
            offset = 0
            for block in _array_chunks(ids):
                # Every device checks its local span. Only a scalar crosses the
                # host boundary, even for a global array with separate shards.
                xp = jnp if isinstance(block, jax.Array) else np
                if len(block) and not bool(xp.all(block == start + offset + xp.arange(len(block), dtype=ids.dtype))):
                    contiguous = False
                    break
                offset += len(block)
    if contiguous:
        writer.metadata.setdefault("ordinal_ranges", []).append(key)
        writer.write(key, np.asarray([start, start + count], dtype=np.int64))
    else:
        writer.write(key, ids)


def read_ids(reader,key):
    values = reader.read(key)
    if key in reader.metadata.get("ordinal_ranges",()):
        return np.arange(int(values[0]),int(values[1]),dtype=np.int64)
    return values


def write_stencils(writer, owner, observations, *, budget=None, retained=0):
    """Share ordered left and right interpolation supports in first-occurrence order."""
    from ._stencil_codes import stencil_codes, index_blocks

    patterns = {}
    offsets = [0]
    for side, matrix in observations.items():
        codes = stencil_codes(matrix, patterns, offsets, budget, retained)
        writer.write_chunks(path(owner, f"parallel/faces/{side}/stencil"), (matrix.shape[0],), np.int32, codes)
    prefix = path(owner, "parallel/faces/stencils")
    writer.write_chunks(prefix + "/indices", (offsets[-1],), np.int32, index_blocks(patterns))
    writer.write(prefix + "/indptr", np.asarray(offsets, np.int32))


def write_matrix(writer, name, matrices, cuts, *, stencils=False, patterns=None):
    """Store unpadded owner rows and only the remote column IDs each peer needs."""
    received = {}
    for owner, matrix in enumerate(matrices):
        write_matrix_owner(writer, name, owner, matrix, cuts, received,
                           stencils=stencils, patterns=patterns)
    finish_matrix(writer, name, cuts, received, max(matrix.nnz for matrix in matrices), stencils=stencils)


def write_matrix_owner(writer, name, owner, matrix, cuts, received, *, stencils=False, patterns=None):
    if hasattr(matrix, "device_windows"):
        def leaves():
            for _, _, ptr, cols, values in matrix.device_windows():
                yield ptr, cols, values

        _write_sparse_leaves(writer, path(owner, name), matrix.shape[0], matrix.nnz,
                             matrix.dtype, leaves, stencils, patterns, owner)
        if len(cuts) > 2:
            _remote_columns(received, owner, cuts, (cols for _, _, _, cols, _ in matrix.device_windows()))
        return
    write_matrix_windows(writer, name, owner, [matrix], cuts, received,
                         patterns=patterns, stencils=stencils)


def _remote_columns(received, owner, cuts, column_blocks):
    if len(cuts) == 2:
        return
    # A receiver needs a remote column only once, independently of how many
    # nonzeros reference it. This avoids sorting a copy of all off-slab nonzeros.
    present = np.zeros(cuts[-1], dtype=bool)
    for cols in column_blocks:
        if isinstance(cols, jax.Array):
            cols = jax.numpy.unique(cols)
        present[np.asarray(cols)] = True
    for source, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        if source != owner and present[a:b].any():
            received[owner, source] = (a + np.flatnonzero(present[a:b])).astype(np.int32)


def _write_sparse_leaves(writer, prefix, rows, nnz, dtype, leaves, stencils, patterns, owner):
    if max(nnz, rows) > np.iinfo(np.int32).max:
        raise ValueError(f"Sparse matrix {prefix} exceeds the 32-bit sparse index limit")
    writer.write_chunks(prefix + "/data", (nnz,), dtype, (data for _, _, data in leaves()))
    if stencils:
        return

    def pointers():
        yield np.zeros(1, np.int32)
        offset = 0
        for ptr, cols, _ in leaves():
            yield offset + ptr[1:]
            offset += len(cols)

    for key, count, chunks in (("indices", nnz, lambda: (cols for _, cols, _ in leaves())),
                               ("indptr", rows + 1, pointers)):
        location = prefix + "/" + key
        if patterns is not None:
            # Match against the existing manifest hash independent of window boundaries.
            # Hash at most one local index slice at a time.
            candidates = patterns.setdefault((owner, key, count), {})
            if candidates:
                digest = hashlib.sha256()
                for block in chunks():
                    for start in range(0, len(block), 131072):
                        digest.update(np.asarray(block[start:start + 131072], dtype="<i4", order="C"))
                prior = candidates.get(digest.hexdigest())
                if prior is not None:
                    writer.alias(location, prior)
                    continue
        writer.write_chunks(location, (count,), np.int32, chunks())
        if patterns is not None:
            candidates[writer.content_digest(location)] = location


def write_matrix_windows(writer, name, owner, blocks, cuts, received, *, patterns=None, stencils=False):
    """Stream consecutive CSR row windows into one canonical owner matrix."""
    for block in blocks:
        block.sum_duplicates()
        block.sort_indices()
    nnz = sum(block.nnz for block in blocks)
    rows = sum(block.shape[0] for block in blocks)
    if cuts[-1] > np.iinfo(np.int32).max:
        raise ValueError(f"Sparse matrix {name} exceeds the 32-bit column limit")

    def leaves():
        return ((b.indptr, b.indices, b.data) for b in blocks)

    _write_sparse_leaves(writer, path(owner, name), rows, nnz, blocks[0].dtype, leaves,
                         stencils, patterns, owner)
    _remote_columns(received, owner, cuts, (block.indices for block in blocks))
    return nnz


def finish_matrix(writer, name, cuts, received, max_nnz, *, stencils=False):
    parts = len(cuts) - 1
    delta = sorted({(owner-source) % parts for owner, source in received})
    for d in delta:
        for owner in range(parts):
            source, receiver = (owner-d) % parts, (owner+d) % parts
            empty = np.empty(0, np.int32)
            recv = received.get((owner, source), empty)
            send = received.get((receiver, owner), empty) - cuts[owner]
            writer.write(path(owner, f"{name}/halo/recv_{d}"), recv.astype(np.int32, copy=False))
            writer.write(path(owner, f"{name}/halo/send_{d}"), send.astype(np.int32, copy=False))
    writer.metadata.setdefault("matrices", {})[name] = dict(
        nnz=max(1, max_nnz), delta=delta,
        width=max(map(len, received.values()), default=0), stencils=stencils)


def read_stencils(reader, owner):
    return tuple(reader.read(path(owner, "parallel/faces/stencils/" + key)) for key in ("indptr", "indices"))


def read_csr(reader, name, owner, ncols, *, stencils=None):
    prefix = path(owner, name)
    data = reader.read(prefix + "/data")
    if stencils is not None:
        codes = reader.read(prefix + "/stencil")
        return expand_face_stencils(stencils, codes, data, ncols)
    ptr, indices = (reader.read(prefix + "/" + k) for k in ("indptr", "indices"))
    return sparse.csr_matrix((data, indices, ptr), shape=(len(ptr)-1,ncols))


def expand_face_stencils(stencils, codes, data, ncols):
    offsets, template = stencils
    width = offsets[codes + 1] - offsets[codes]
    ptr = np.empty(len(codes) + 1, np.int32)
    ptr[0] = 0
    np.cumsum(width, out=ptr[1:])
    indices = np.empty(len(data), np.int32)
    for first in range(0, len(codes), 4096):
        last = min(len(codes), first + 4096)
        a,b = ptr[first],ptr[last]
        starts = offsets[codes[first:last]] - ptr[first:last]
        indices[a:b] = template[np.arange(a,b) + np.repeat(starts, width[first:last])]
    return sparse.csr_matrix((data, indices, ptr), shape=(len(codes),ncols))


def stiffness_difference(matrix, common, device):
    """Restrict the extra multiplication to changed entries, with no numerical pruning."""
    from jax.experimental.sparse import BCSR

    difference = matrix - common
    difference.sum_duplicates()
    difference.eliminate_zeros()
    difference.sort_indices()
    arrays = jax.device_put((difference.data, difference.indices, difference.indptr), device)
    return BCSR(arrays, shape=difference.shape, indices_sorted=True, unique_indices=True)


def transpose_rows(matrix, capacity):
    trans = matrix.T.tocsr()
    trans.sort_indices()
    return padded(trans.data, capacity), padded(trans.indices, capacity), trans.indptr


def load_matrix(reader, mesh, name, source, target, *, matrices=None, transpose=False, local_transpose=False):
    desc = reader.metadata["matrices"][name]
    delta, width, nnz = tuple(desc["delta"]), desc["width"], desc["nnz"]
    ext = source.cap + len(delta)*width
    pieces, back = {}, {}
    for owner, owned in source.ids_by_owner.items():
        A = read_csr(reader, name, owner, source.n) if matrices is None else matrices[owner]
        if A.shape[0] != np.count_nonzero(target.ids_by_owner[owner] >= 0):
            raise ValueError(f"Wrong number of rows for {name} on owner {owner}")
        send = np.zeros((len(delta), width), np.int32)
        valid = np.zeros_like(send, dtype=bool)
        keys = np.arange(ext, dtype=np.int64) + source.n
        keys[:source.cap] = np.where(owned >= 0, owned, keys[:source.cap])
        for k,d in enumerate(delta):
            prefix = path(owner, name + "/halo")
            recv = reader.read(f"{prefix}/recv_{d}")
            to_send = reader.read(f"{prefix}/send_{d}")
            send[k,:len(to_send)] = to_send
            valid[k,:len(to_send)] = True
            start = source.cap + k*width
            keys[start:start+len(recv)] = recv
        order = np.argsort(keys, kind="stable").astype(np.int32)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(ext,dtype=np.int32)
        ptr = padded(A.indptr, target.cap+1, A.nnz)
        idx = np.searchsorted(keys[order], A.indices).astype(np.int32)
        if not np.array_equal(keys[order][idx], A.indices):
            raise ValueError(f"Incomplete route in {name} on owner {owner}")
        empty = (np.zeros(1), np.zeros(1,np.int32), np.zeros(1,np.int32))
        T = empty
        if transpose or local_transpose:
            local = sparse.csr_matrix((A.data, idx, ptr),shape=(target.cap,ext))
            T = transpose_rows(local, nnz)
            if local_transpose:
                if delta or not np.array_equal(order,np.arange(ext)):
                    raise ValueError(f"Expected plane-local rows for {name}")
                perm = np.arange(target.cap, dtype=np.int32)
                back[owner] = (*T, *empty, send, valid, perm, perm)
        transpose_arrays = T if transpose else empty
        pieces[owner] = (padded(A.data,nnz), padded(idx,nnz), ptr, *transpose_arrays, send, valid, order, inverse)
    def place(rows, rows_cap, cols_cap):
        arrays = tuple(owner_array(mesh, {p:x[i] for p,x in rows.items()}, packed=True) for i in range(10))
        cls = HaloCSR
        if mesh.size == 1 and mesh.devices.flat[0].platform == "gpu" and not delta:
            data, _, ptr, trans, _, tptr, _, _, order, _ = rows[0]
            if (ptr[-1] == len(data) and (len(tptr) == 1 or tptr[-1] == len(trans))
                    and np.array_equal(order, np.arange(cols_cap))):
                cls = LocalCSR
        return cls(arrays,mesh,rows_cap,cols_cap,delta,width)
    result = place(pieces,target.cap,source.cap)
    return (result,place(back,source.cap,target.cap)) if local_transpose else result


@dataclass(frozen=True)
class MatrixAction:
    matrix: object
    left: object

    def __matmul__(self, values):
        return (self.matrix @ values) * self.left[:,None]


jax.tree_util.register_dataclass(MatrixAction, data_fields=["matrix","left"], meta_fields=[])
