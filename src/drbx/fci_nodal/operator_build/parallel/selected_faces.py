"""Retain the interpolation inputs of selected faces for one build owner."""
import jax
import jax.numpy as jnp
import numpy as np

from ...geometry_build.face_bank import InterfaceFaces, gather_rows


# Left and right owner, left and right Cartesian footpoints, connection length.
COLUMNS = (0, 1, 5, 6, 7, 8, 9)


def capture(view, ids):
    if not isinstance(view, InterfaceFaces) or not len(ids):
        return None
    try:
        return view.take_columns("faces", ids, COLUMNS)
    except MemoryError:
        # The selection is complete. Its IDs suffice for the ordinary bounded reread.
        return None


@jax.jit
def _rotate_owners(rows, shift, nodes):
    return rows.at[:, :2].set((rows[:, :2] + shift[:, None]) % nodes)


class SelectedFaces:
    """Periodic images share one physical payload and differ only in their owner shift."""

    def __init__(self):
        self.sources = {}
        self.spans = []
        self.nbytes = 0

    def append(self, source, plane, count, rows):
        if source not in self.sources:
            self.sources[source] = (plane, rows)
            self.nbytes += rows.nbytes
        first_plane, _ = self.sources[source]
        self.spans.append((source, count, plane - first_plane))

    def order(self, permutation, layout, budget, retained):
        # Original and packed slabs coexist until concatenation finishes. The
        # integer address and shift vectors briefly coexist in both row orders.
        budget.require(2*self.nbytes + 40*len(permutation), "Retained interpolation rows", retained=retained)
        first = next(iter(self.sources.values()))[1]
        sharding = first.sharding
        devices = tuple(sharding.mesh.devices.flat)
        chunks = {device: [] for device in devices}
        offsets = {}
        width = 0
        for source, (_, data) in self.sources.items():
            offsets[source] = width
            width += len(data)//len(devices)
            for shard in data.addressable_shards:
                chunks[shard.device].append(shard.data)
        packed = [jnp.concatenate(chunks[device]) for device in devices]
        self.rows = jax.make_array_from_single_device_arrays((len(devices)*width, len(COLUMNS)), sharding, packed)

        addresses = np.empty(len(permutation), np.int64)
        shifts = np.empty(len(permutation), np.int64)
        begin = 0
        for source, count, shift in self.spans:
            local_width = len(self.sources[source][1])//len(devices)
            device, row = np.divmod(np.arange(count), local_width)
            span = slice(begin, begin+count)
            addresses[span] = device*width + offsets[source] + row
            shifts[span] = shift * layout.P
            begin += count
        self.addresses = addresses[permutation]
        self.shifts = shifts[permutation]
        self.nodes = layout.nodes
        self.nbytes = self.rows.nbytes + self.addresses.nbytes + self.shifts.nbytes
        self.sources.clear()
        self.spans.clear()

    def read(self, span, budget, retained):
        rows = gather_rows(self.rows, self.addresses[span], tuple(range(len(COLUMNS))), budget, retained)
        shift = self.shifts[span]
        if np.any(shift):
            shift = np.pad(shift, (0, len(rows)-len(shift)), mode="edge")
            rows = _rotate_owners(rows, jax.device_put(shift, rows.sharding), self.nodes)
        return rows
