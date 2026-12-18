"""Canonical one-dimensional outputs with independently placed device chunks."""
import jax
import jax.numpy as jnp
import numpy as np

from ...build_mesh import current_mesh, local_prefix


def _devices():
    mesh = current_mesh()
    return tuple(mesh.devices.flat) if mesh is not None else (jax.local_devices()[0],)


def local_chunks(array, count):
    """Trim source padding independently, avoiding redistribution of its tail."""
    values = jnp.asarray(array)
    for shard in sorted(values.addressable_shards, key=lambda s: s.index[0].start or 0):
        if shard.replica_id:
            continue
        start = shard.index[0].start or 0
        rows = min(len(shard.data), count - start)
        if rows > 0:
            yield local_prefix(shard.data, rows)


class DeviceVector:
    """Chunks are in canonical row order. Only explicitly requested rows move."""

    def __init__(self, chunks):
        self.chunks = tuple(chunk for chunk in chunks if len(chunk))
        if any(chunk.ndim != 1 or chunk.dtype != np.float64 for chunk in self.chunks):
            raise ValueError("Expected one-dimensional float64 output chunks")
        self.ends = np.cumsum([len(chunk) for chunk in self.chunks], dtype=np.int64)
        self.shape = (int(self.ends[-1]) if len(self.ends) else 0,)
        self.dtype = np.dtype(np.float64)
        self.nbytes = self.shape[0] * self.dtype.itemsize

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise ValueError("Select a contiguous vector window, or explicitly route row IDs")
        lo, hi, _ = key.indices(len(self))
        if hi <= lo:
            return jnp.empty(0, self.dtype)
        i = int(np.searchsorted(self.ends, lo, side="right"))
        device = self.chunks[i].device
        if lo == (self.ends[i-1] if i else 0) and hi == self.ends[i]:
            return self.chunks[i]
        output = np.empty(hi-lo, self.dtype)
        offset = lo
        while lo < hi:
            start = self.ends[i-1] if i else 0
            stop = min(int(self.ends[i]), hi)
            output[lo-offset:stop-offset] = np.asarray(self.chunks[i])[lo-start:stop-start]
            lo, i = stop, i+1
        return jax.device_put(output, device)

    def take(self, ids, device):
        ids = np.asarray(ids, np.int64)
        if not len(ids):
            return jnp.empty(0, self.dtype, device=device)
        if ids.min() < 0 or ids.max() >= len(self):
            raise IndexError("Vector row outside source chunks")
        if len(ids) == 1 or np.all(np.diff(ids) == 1):
            return jax.device_put(self[int(ids[0]):int(ids[-1])+1], device)
        source = np.searchsorted(self.ends, ids, side="right")
        order = np.argsort(source, kind="stable")
        bounds = np.r_[0, np.flatnonzero(np.diff(source[order]))+1, len(order)]
        result = np.empty(len(ids), self.dtype)
        for a,b in zip(bounds[:-1],bounds[1:]):
            at = order[a:b]
            source_id = source[at[0]]
            start = self.ends[source_id-1] if source_id else 0
            result[at] = np.asarray(self.chunks[source_id])[ids[at]-start]
        return jax.device_put(result, device)

    def permute(self, order, chunk):
        if len(order) != len(self):
            raise ValueError("Incomplete output row permutation")
        devices = _devices()
        return DeviceVector(self.take(order[lo:lo+chunk],devices[i%len(devices)])
                            for i,lo in enumerate(range(0,len(order),chunk)))
