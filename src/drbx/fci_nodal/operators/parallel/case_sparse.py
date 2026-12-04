"""Compact canonical sparse rows and the addressable halo routes used to apply them."""
from dataclasses import dataclass

import jax
import numpy as np
from scipy import sparse

from .owner_routes import owner_array
from .owner_sparse import HaloCSR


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
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError(f"Expected a one-dimensional integer layout for {key}")
    if len(ids) < 2 or (int(ids[-1])-int(ids[0])==len(ids)-1 and np.all(np.diff(ids)==1)):
        first = int(ids[0]) if len(ids) else 0
        writer.metadata.setdefault("ordinal_ranges",[]).append(key)
        writer.write(key,np.asarray([first,first+len(ids)],dtype=np.int64))
    else:
        writer.write(key,ids)


def read_ids(reader,key):
    values = reader.read(key)
    if key in reader.metadata.get("ordinal_ranges",()):
        return np.arange(int(values[0]),int(values[1]),dtype=np.int64)
    return values


def write_stencils(writer, owner, observations, *, budget=None, retained=0):
    """Share entire ordered index rows between left and right observations."""
    patterns = {}
    offsets = [0]
    indices = []
    for name, matrix in observations.items():
        row_ids = np.empty(matrix.shape[0], np.int32)
        for start in range(0, len(row_ids), 8192):
            stop = min(start + 8192, len(row_ids))
            if budget is not None:
                # Only unseen supports enter the dictionary. Reserve the next
                # row block as all misses, including Python keys and array views.
                nnz = int(matrix.indptr[stop]) - int(matrix.indptr[start])
                used = retained + row_ids.nbytes + 352 * len(indices) + 4 * offsets[-1]
                budget.require(352 * (stop - start) + 4 * nnz, "Shared face stencils", retained=used)
            pairs = zip(matrix.indptr[start:stop], matrix.indptr[start + 1:stop + 1])
            for row, (a, b) in enumerate(pairs, start):
                key = matrix.indices[a:b].astype(np.int32, copy=False).tobytes()
                index = patterns.get(key)
                if index is None:
                    index = len(indices)
                    patterns[key] = index
                    indices.append(np.frombuffer(key, dtype=np.int32))
                    offsets.append(offsets[-1] + int(b-a))
                    if offsets[-1] > np.iinfo(np.int32).max:
                        raise ValueError("Shared face stencil table exceeds the 32-bit sparse index limit")
                row_ids[row] = index
        writer.write(path(owner, f"parallel/faces/{name}/stencil"), row_ids)
    if budget is not None:
        used = retained + 352 * len(indices) + 4 * offsets[-1]
        budget.require(4 * (offsets[-1] + len(offsets)), "Shared stencil index arrays", retained=used)
    writer.write(path(owner, "parallel/faces/stencils/indices"), np.concatenate(indices) if indices else np.empty(0, np.int32))
    writer.write(path(owner, "parallel/faces/stencils/indptr"), np.asarray(offsets, np.int32))


def write_matrix(writer, name, matrices, cuts, *, stencils=False, patterns=None):
    """Store unpadded owner rows and only the remote column IDs each peer needs."""
    received = {}
    for owner, matrix in enumerate(matrices):
        write_matrix_owner(writer, name, owner, matrix, cuts, received,
                           stencils=stencils, patterns=patterns)
    finish_matrix(writer, name, cuts, received, max(matrix.nnz for matrix in matrices), stencils=stencils)


def write_matrix_owner(writer, name, owner, matrix, cuts, received, *, stencils=False, patterns=None):
    matrix.sum_duplicates()
    matrix.sort_indices()
    if max(matrix.nnz,*matrix.shape) > np.iinfo(np.int32).max:
        raise ValueError(f"Sparse matrix {name} on owner {owner} exceeds the 32-bit index limit")
    prefix = path(owner, name)
    writer.write(prefix + "/data", matrix.data)
    if not stencils:
        for key,values in (("indices",matrix.indices),("indptr",matrix.indptr)):
            values = values.astype(np.int32,copy=False)
            destination = prefix+"/"+key
            candidates = [] if patterns is None else patterns.setdefault((owner,key,values.shape),[])
            match = next((other for other,prior in candidates
                          if all(np.array_equal(prior[a:a+131072], values[a:a+131072])
                                 for a in range(0, len(values), 131072))), None)
            if match is None:
                writer.write(destination,values)
                candidates.append((destination,values))
            else:
                writer.alias(destination,match)
    _remote_columns(received, owner, cuts, (matrix,))


def _remote_columns(received, owner, cuts, blocks):
    if len(cuts) == 2:
        return
    # A receiver needs a remote column only once, independently of how many
    # nonzeros reference it. This avoids sorting a copy of all off-slab nonzeros.
    present = np.zeros(cuts[-1], dtype=bool)
    for matrix in blocks:
        present[matrix.indices] = True
    for source, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        if source != owner and present[a:b].any():
            received[owner, source] = (a + np.flatnonzero(present[a:b])).astype(np.int32)


def write_matrix_windows(writer, name, owner, blocks, cuts, received, *, patterns=None):
    """Stream consecutive CSR row windows into one canonical owner matrix."""
    for block in blocks:
        block.sum_duplicates()
        block.sort_indices()
    nnz = sum(block.nnz for block in blocks)
    rows = sum(block.shape[0] for block in blocks)
    if max(nnz, rows, cuts[-1]) > np.iinfo(np.int32).max:
        raise ValueError(f"Sparse matrix {name} on owner {owner} exceeds the 32-bit index limit")

    def pointers():
        yield np.zeros(1, np.int32)
        offset = 0
        for block in blocks:
            yield offset + block.indptr[1:]
            offset += block.nnz

    prefix = path(owner, name)
    writer.write_chunks(prefix + "/data", (nnz,), blocks[0].data.dtype, (b.data for b in blocks))
    def write_pattern(key, count, chunks):
        shape = (count,)
        location = prefix + "/" + key
        for prior_path, prior in (patterns or {}).get((owner,key,shape),()):
            offset = 0
            for chunk in chunks():
                end = offset + len(chunk)
                if not np.array_equal(prior[offset:end],chunk):
                    break
                offset = end
            else:
                if offset == count:
                    writer.alias(location,prior_path)
                    return
        writer.write_chunks(location,shape,np.int32,chunks())

    write_pattern("indices",nnz,lambda:(b.indices for b in blocks))
    write_pattern("indptr",rows+1,pointers)
    _remote_columns(received, owner, cuts, blocks)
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
    if stencils is None:
        ptr, indices = (reader.read(prefix + "/" + k) for k in ("indptr", "indices"))
    else:
        offsets, template = stencils
        ids = reader.read(prefix + "/stencil")
        width = offsets[ids + 1] - offsets[ids]
        ptr = np.empty(len(ids) + 1, np.int32)
        ptr[0] = 0
        np.cumsum(width, out=ptr[1:])
        indices = np.empty(len(data), np.int32)
        for first in range(0, len(ids), 4096):
            last = min(len(ids), first + 4096)
            a,b = ptr[first],ptr[last]
            starts = offsets[ids[first:last]] - ptr[first:last]
            indices[a:b] = template[np.arange(a,b) + np.repeat(starts, width[first:last])]
    return sparse.csr_matrix((data, indices, ptr), shape=(len(ptr)-1,ncols))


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
        return HaloCSR(arrays,mesh,rows_cap,cols_cap,delta,width)
    result = place(pieces,target.cap,source.cap)
    return (result,place(back,source.cap,target.cap)) if local_transpose else result


@dataclass(frozen=True)
class MatrixAction:
    matrix: object
    left: object

    def __matmul__(self, values):
        return (self.matrix @ values) * self.left[:,None]


jax.tree_util.register_dataclass(MatrixAction, data_fields=["matrix","left"], meta_fields=[])
