"""Assemble the SBP energy factors by destination row on the build mesh."""

from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
from scipy import sparse

from ..build_mesh import current_mesh
from ..operator_build.parallel.row_csr import RowCSR


def _bucket(n):
    return 1 << (max(1, int(n)) - 1).bit_length()


def _block_rows(matrix, tile):
    """The final partial block is zero padded. Column and row IDs stay canonical."""
    matrix = matrix.tocsr()
    shape = tuple((n + tile - 1) // tile * tile for n in matrix.shape)
    if shape != matrix.shape:
        extra = shape[0] - matrix.shape[0]
        ptr = np.pad(matrix.indptr, (0, extra), constant_values=matrix.nnz)
        matrix = sparse.csr_matrix((matrix.data, matrix.indices, ptr), shape=shape)
    return matrix.tobsr(blocksize=(tile, tile))


def _products(factors, first, stop):
    """Symbolic block join for owned A columns in A.T diag(c) B."""
    keys, left_data, weights, right_data = [], [], [], []
    for left, coefficient_offset, right, counts in factors:
        begin, end = left.indptr[[first, stop]]
        if begin == end:
            continue
        offset = left.indices[begin:end]
        output_row = np.repeat(np.arange(stop-first, dtype=np.int32), np.diff(left.indptr[first:stop+1]))
        right_size = counts[offset]
        repeats = np.repeat(np.arange(len(offset), dtype=np.int32), right_size)
        if not len(repeats):
            continue
        starts = np.cumsum(right_size) - right_size
        right_ids = right.indptr[offset[repeats]] + np.arange(len(repeats)) - starts[repeats]
        col = right.indices[right_ids]
        keys.append((output_row[repeats].astype(np.int64) << 32) | col)
        left_data.append(left.data[begin + repeats])
        weights.append((coefficient_offset + offset[repeats]).astype(np.int32))
        right_data.append(right.data[right_ids])
    if not keys:
        return None
    keys, address = np.unique(np.concatenate(keys), return_inverse=True)
    keys = np.stack((keys >> 32, keys & 0xffffffff), axis=1)
    return keys, address.astype(np.int32), tuple(map(np.concatenate, (left_data, weights, right_data)))


@lru_cache(maxsize=16)
def _product_kernel(mesh, tile, rows):
    spec = P(mesh.axis_names[0])

    def local(table, left, weight, right, address, row_tile, columns, valid_rows):
        # Destinations contain all terms for their assigned rows. Floating
        # contributions use the original order of energy factors.
        products = (left * table[weight, None, :]) @ right
        result = jnp.zeros((len(columns), tile, tile), left.dtype).at[address].add(products, mode='drop')
        row = row_tile[:, None, None] * tile + jnp.arange(tile)[None, :, None]
        row = jnp.broadcast_to(row, result.shape)
        col = jnp.broadcast_to(columns[:, None, :], result.shape)
        valid = (row < valid_rows) & (col >= 0) & (result != 0)
        ids = jnp.where(valid, (row.astype(jnp.int64) << 32) | col.astype(jnp.int64),
                        jnp.iinfo(jnp.int64).max)
        order = jnp.argsort(ids.ravel())
        counts = jnp.zeros(rows + 1, jnp.int32).at[jnp.where(valid, row + 1, rows + 1)].add(1, mode='drop')
        return jnp.cumsum(counts, dtype=jnp.int32), col.ravel()[order], result.ravel()[order]

    axes = (None, 0, 0, 0, 0, 0, 0, 0)
    return jax.jit(jax.shard_map(jax.vmap(local, in_axes=axes), mesh=mesh, in_specs=(P(), *(spec,)*7), out_specs=spec,
                                 check_vma=False))


def assemble_energy(factors, weights, nodes, planes, width, total, *, workspace):
    """Return compressed global columns in local row order.

    Static SBP derivative/trace sparsity supplies the joins. Only bounded tiles
    of their numerical products run at once and each destination has one device.
    """
    mesh = current_mesh()
    if mesh is None:
        mesh = jax.sharding.Mesh(np.array(jax.local_devices()[:1]), ('work',))
    tile = 8
    shared = jax.sharding.NamedSharding(mesh, P())
    values, base, offset = [], {}, 0
    for key, weight in weights.items():
        base[key] = offset
        coeff = jnp.pad(weight, (0, (-len(weight)) % tile)).reshape(-1, tile)
        values.append(jax.device_put(coeff, shared))
        offset += len(coeff)
    # The extracted window coefficients are repeatedly referenced by several
    # derivative factors. Replicating this bounded table avoids a collective
    # for each sparse product. Raw maps and completed rows remain sharded.
    table = jnp.concatenate(values)
    workspace -= table.nbytes * mesh.size
    factors_bsr = []
    for a, key, b in factors:
        left = _block_rows(a.T.tocsr()[nodes], tile)
        right = _block_rows(b, tile)
        factors_bsr.append((left, base[key], right, np.diff(right.indptr)))
    count = (len(nodes) + tile - 1) // tile
    # A few rows per lane bound the large core and Fourier products at high N.
    unit = min(8, max(1, (count + mesh.size - 1) // mesh.size))
    sharding = jax.sharding.NamedSharding(mesh, P(mesh.axis_names[0]))
    blocks = []
    first = 0
    while first < count:
        starts = list(range(first, min(count, first + mesh.size * unit), unit))
        work = [_products(factors_bsr, a, min(a + unit, count)) for a in starts]
        capacity = _bucket(max((len(item[1]) for item in work if item is not None), default=0))
        outputs = _bucket(max((len(item[0]) for item in work if item is not None), default=0))
        needed = mesh.size * (capacity * (4*tile*tile+tile)*8 + outputs * tile*tile*48)
        if needed > workspace and unit > 1:
            unit = max(1, unit // 2)
            continue
        if needed > workspace:
            raise MemoryError(f"SBP stiffness block products require {needed} bytes, available {workspace}")
        left = np.zeros((mesh.size, capacity, tile, tile))
        right = np.zeros_like(left)
        weight = np.zeros((mesh.size, capacity), np.int32)
        addr = np.full((mesh.size, capacity), outputs, np.int32)
        row = np.full((mesh.size, outputs), unit, np.int32)
        col = np.full((mesh.size, outputs, tile), -1, np.int32)
        valid = np.zeros(mesh.size, np.int32)
        for i, (start, item) in enumerate(zip(starts, work, strict=True)):
            valid[i] = min(len(nodes)-start*tile, unit*tile)
            if item is None:
                continue
            keys, dest, (lhs, coeff, rhs) = item
            left[i, :len(dest)], weight[i, :len(dest)], right[i, :len(dest)] = lhs, coeff, rhs
            addr[i, :len(dest)] = dest
            row[i, :len(keys)] = keys[:, 0]
            columns = keys[:, 1, None] * tile + np.arange(tile)
            inside = columns < len(planes) * width
            mapped = planes[np.minimum(columns // width, len(planes) - 1)] * width + columns % width
            col[i, :len(keys)] = np.where(inside, mapped, -1)
        inputs = (jax.device_put(x, sharding) for x in (left, weight, right, addr, row, col, valid))
        ptr, indices, data = _product_kernel(mesh, tile, unit*tile)(table, *inputs)
        lengths = np.asarray(ptr[:, -1])
        for i, start in enumerate(starts):
            nrows, n = int(valid[i]), int(lengths[i])
            blocks.append((start*tile, start*tile+nrows, ptr.addressable_shards[i].data[0, :nrows+1],
                           indices.addressable_shards[i].data[0, :n], data.addressable_shards[i].data[0, :n]))
        first += len(starts) * unit
    return RowCSR((len(nodes), total * width), blocks)


@jax.jit
def _merge_gram(ptr, col, data, grow, gcol, gram, start, ncols):
    """Coalesce the ordered sparse union on the device owning the output rows."""
    rows = len(ptr) - 1
    r = jnp.searchsorted(ptr[1:], jnp.arange(len(data)), side="right")
    old = r.astype(jnp.int64) * ncols + col
    extra = (grow[:, None] - start).astype(jnp.int64)*ncols + gcol
    keys = jnp.concatenate((old, extra.ravel()))
    values = jnp.concatenate((data, gram.ravel()))
    order = jnp.argsort(keys, stable=True)
    keys, values = keys[order], values[order]
    new = jnp.r_[True, keys[1:] != keys[:-1]]
    group = jnp.cumsum(new) - 1
    sums = jnp.zeros_like(values).at[group].add(values)
    unique = jnp.zeros_like(keys).at[group].set(keys)
    keep = (sums != 0) & (jnp.arange(len(keys)) <= group[-1])
    slots = jnp.nonzero(keep, size=len(keys), fill_value=0)[0]
    pointers = jnp.zeros(rows+1, jnp.int32).at[jnp.where(keep, unique // ncols + 1, rows+1)].add(1, mode="drop")
    return jnp.cumsum(pointers, dtype=jnp.int32), (unique[slots] % ncols).astype(jnp.int32), sums[slots]


def add_dirichlet_grams(neumann, grams, owner_begin, width, budget, retained):
    """Add each active wall Gram to its canonical destination rows exactly once."""
    if not hasattr(neumann, "device_windows"):
        neumann = RowCSR.from_blocks(neumann.shape[1], [neumann])
    blocks = []
    for a, b, ptr, col, data in neumann.device_windows():
        # A reducer window may straddle two launch planes in a custom layout.
        lo = a
        while lo < b:
            plane = (lo + owner_begin) // width
            base = plane*width
            hi = min(b, base+width-owner_begin)
            if lo == a and hi == b:
                pointers, columns, values = ptr, col, data
            else:
                pointers = ptr[lo-a:hi-a+1]
                left, right = int(pointers[0]), int(pointers[-1])
                pointers, columns, values = pointers-left, col[left:right], data[left:right]
            if plane in grams:
                active, gram = grams[plane]
                active = np.asarray(active)
                chosen = np.flatnonzero((active + base >= lo+owner_begin) & (active + base < hi+owner_begin))
                if len(chosen):
                    size = len(values) + len(chosen)*len(active)
                    budget.require(112*size, "Dirichlet sparse row union", retained=retained)
                    device = gram.device if isinstance(gram, jax.Array) else jax.devices()[0]
                    args = (pointers, columns, values, active[chosen]+base, active+base, gram[chosen])
                    pointers, columns, values = _merge_gram(*(jax.device_put(x, device) for x in args),
                                                            lo+owner_begin, neumann.shape[1])
                    count = int(pointers[-1])
                    columns, values = columns[:count], values[:count]
            blocks.append((lo, hi, pointers, columns, values))
            lo = hi
    return RowCSR(neumann.shape, blocks)
