"""Canonical face and wall rows with lazy field-period copies."""

from __future__ import annotations

from dataclasses import asdict

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec
import numpy as np

from ..build_mesh import current_mesh


class RowBlocks:
    """Disjoint, consecutive rows stored on the device that produced them."""

    def __init__(self, blocks, width):
        self.blocks = tuple(block for block in blocks if len(block))
        self.ends = np.cumsum([len(block) for block in self.blocks], dtype=np.int64)
        self.shape = (int(self.ends[-1]) if len(self.ends) else 0, width)
        self.dtype = np.dtype(np.float64)
        self.ndim = 2
        for block in self.blocks:
            if block.ndim != 2 or block.shape[1] != width or block.dtype != self.dtype:
                raise ValueError(f"Expected float64 geometry rows with {width} columns")

    def __len__(self):
        return self.shape[0]

    def pieces(self, ids):
        source = np.searchsorted(self.ends, ids, side="right")
        for index in np.unique(source):
            where = np.flatnonzero(source == index)
            start = self.ends[index-1] if index else 0
            rows = self.blocks[index]
            local = ids[where] - start
            # Contiguous reads are common during operator construction. Slice
            # directly to avoid compiling one indexed gather per request size.
            if len(local) == 1 or np.all(np.diff(local) == 1):
                yield where, rows[int(local[0]):int(local[-1])+1]
            else:
                yield where, rows[local]


def _blocks(value, width, mesh):
    if isinstance(value, RowBlocks):
        return value
    if value.ndim != 2 or value.shape[1] != width or value.dtype != np.float64:
        raise ValueError(f"Expected float64 geometry rows with {width} columns")
    if mesh is None:
        return RowBlocks([value], width)
    step = max(1, (len(value) + mesh.size - 1) // mesh.size)
    return RowBlocks([jax.device_put(value[i*step:(i+1)*step], d)
                      for i, d in enumerate(mesh.devices.flat)], width)


class IndexedGeometry:
    """Polygon rows followed by source-plane, field-period and triangle order."""

    def __init__(self, options, plane_nodes, polygon_faces, wall, source_faces):
        self.mesh = current_mesh()
        self._wall = _blocks(wall, 10, self.mesh)
        self._polygon = _blocks(polygon_faces, 11, self.mesh)
        self._source = tuple(_blocks(rows, 11, self.mesh) for rows in source_faces)
        self._planes = options.planes
        self._copies = options.field_periods if options.symmetry == 'nfp' else 1
        self._period_angle = 2 * np.pi / options.field_periods
        self._plane_nodes = plane_nodes
        if len(self._source) * self._copies != self._planes:
            raise ValueError('Missing independent source planes')
        counts = np.asarray([len(plane) for plane in self._source], dtype=np.int64)
        self._starts = len(self._polygon) + np.r_[0, np.cumsum(self._copies * counts)]
        total = int(self._starts[-1])
        self.info = dict(N=options.resolution, E=self._planes, P=plane_nodes,
                         NN=plane_nodes * self._planes)
        self.source_geometry = dict(symmetry=options.symmetry, field_periods=options.field_periods,
                                    field_filter=asdict(options.field_filter))
        self.entries = dict(faces=dict(shape=(total, 11), dtype='float64'),
                            wall=dict(shape=wall.shape, dtype='float64'),
                            face_splice_provenance=dict(shape=(total,), dtype='uint8'))

    @property
    def face_period_planes(self):
        polygon = self._polygon
        if (getattr(polygon, 'source_planes', None) == len(self._source)
                and getattr(polygon, 'planes', None) == self._planes):
            return len(self._source)
        return self._planes

    def period_face_ids(self, ids, copy):
        """Rotate source-period row ordinals without materializing geometry."""
        ids = self._ids("faces", ids)
        if not 0 <= copy < self._planes // self.face_period_planes:
            raise ValueError("Invalid virtual face period")
        if self.face_period_planes == self._planes:
            return ids.copy()
        polygon = ids < len(self._polygon)
        if np.any(ids[polygon] >= self._polygon.source_rows):
            raise ValueError("Expected source-period polygon row IDs")
        result = ids.copy()
        result[polygon] += copy * self._polygon.source_rows
        source = np.searchsorted(self._starts, ids[~polygon], side="right") - 1
        sizes = np.diff(self._starts)[source] // self._copies
        if np.any(ids[~polygon] - self._starts[source] >= sizes):
            raise ValueError("Expected source-period bulk row IDs")
        result[~polygon] += copy * sizes
        return result

    def shape(self, name):
        return self.entries[name]['shape']

    def ranges(self, name, rows=32000):
        if rows <= 0:
            raise ValueError('Geometry chunk size must be positive')
        count = self.shape(name)[0]
        for lo in range(0, count, rows):
            yield lo, min(lo + rows, count)

    def source_face_ranges(self, rows=32000):
        """Canonical source rows sufficient to assemble the complete periodic case."""
        if rows <= 0:
            raise ValueError("Geometry chunk size must be positive")
        if self.face_period_planes == self._planes:
            yield from self.ranges("faces", rows)
            return
        spans = [(0, self._polygon.source_rows)]
        spans.extend((int(start), int(start) + len(block))
                     for start, block in zip(self._starts[:-1], self._source, strict=True))
        for start, stop in spans:
            for lo in range(start, stop, rows):
                yield lo, min(stop, lo + rows)

    def read(self, name, lo, hi):
        if not 0 <= lo <= hi <= self.shape(name)[0]:
            raise IndexError((name, lo, hi))
        return self.take(name, np.arange(lo, hi, dtype=np.int64))

    def owner_windows(self, name, rows):
        """Canonical integer topology from the polygon, bulk and wall producers."""
        from .face_bank import block_owners

        if name == "wall":
            yield from block_owners(self._wall.blocks,1,rows)
            return
        if name != "faces":
            raise ValueError("Unknown owner table")
        source_period = self.face_period_planes < self._planes
        polygon = self._polygon
        for start,raw in block_owners(polygon.blocks,2,rows):
            if hasattr(polygon,"source_rows"):
                copies = 1 if source_period else len(polygon)//polygon.source_rows
                for copy in range(copies):
                    shift = copy*polygon.source_planes*self._plane_nodes
                    yield start+copy*polygon.source_rows,(raw+shift) % (polygon.planes*self._plane_nodes)
            else:
                yield start,raw
        copies = 1 if source_period else self._copies
        for k,source in enumerate(self._source):
            for start,raw in block_owners(source.blocks,2,rows):
                for copy in range(copies):
                    plane = k+copy*len(self._source)
                    offsets = np.array((plane,(plane+1)%self._planes))*self._plane_nodes
                    yield self._starts[k]+copy*len(source)+start,raw+offsets

    def interface_blocks(self, ids):
        """Stored rows of a sorted interface, before applying its bulk rotation."""
        ids = self._ids("faces",ids)
        boundary = len(self._polygon)
        npoly = int(np.searchsorted(ids,boundary))
        blocks = [rows for _,rows in self._polygon.pieces(ids[:npoly])]
        bulk = ids[npoly:]
        if not len(bulk):
            return blocks,npoly,boundary,(0,0),0.
        k = int(np.searchsorted(self._starts,bulk[0],side="right")-1)
        source = self._source[k]
        copy = int((bulk[0]-self._starts[k])//len(source))
        first = self._starts[k]+copy*len(source)
        if bulk[-1]>=first+len(source):
            # One bank describes one rotation of one source interface.
            return None
        blocks.extend(rows for _,rows in source.pieces(bulk-first))
        plane = k+copy*len(self._source)
        offsets = (plane*self._plane_nodes,((plane+1)%self._planes)*self._plane_nodes)
        return blocks,npoly,boundary,offsets,copy*self._period_angle

    def _take_on_device(self, name, ids, device, columns=None):
        if name == 'face_splice_provenance':
            out = (ids >= len(self._polygon)).astype(np.uint8)
            return jax.device_put(out, device) if device is not None else out
        width = self.shape(name)[1] if columns is None else len(columns)
        if device is None:
            output = np.empty((len(ids), width))
        else:
            output = jnp.empty((len(ids), width), dtype=jnp.float64, device=device)

        def write(out, pos, block):
            if device is None:
                out[pos] = np.asarray(block)
                return out
            block = jax.device_put(block, device)
            if len(pos) == len(ids) and np.array_equal(pos, np.arange(len(ids))):
                return block
            return out.at[pos].set(block)

        if name == "wall":
            for pos, block in self._wall.pieces(ids):
                output = write(output, pos, block if columns is None else block[:, columns])
            return output
        polygon = np.flatnonzero(ids < len(self._polygon))
        for pos, block in self._polygon.pieces(ids[polygon]):
            output = write(output, polygon[pos], block if columns is None else block[:, columns])
        source = np.searchsorted(self._starts, ids, side='right') - 1
        for k in np.unique(source[source >= 0]):
            where = np.flatnonzero(source == k)
            copies, rows = np.divmod(ids[where] - self._starts[k], len(self._source[k]))
            for pos, block in self._source[k].pieces(rows):
                actual = k + copies[pos] * len(self._source)
                offsets = np.stack((actual, (actual + 1) % self._planes), axis=1) * self._plane_nodes
                angle = copies[pos] * self._period_angle
                # Transform only the selected owner and angle columns while the
                # records are still on their producing device.
                selected = np.arange(width) if columns is None else columns
                block = block if columns is None else block[:, columns]
                owner_cols = np.flatnonzero(selected < 2)
                angle_cols = np.flatnonzero(selected == 4)
                if isinstance(block, np.ndarray):
                    block = block.copy()
                    block[:, owner_cols] += offsets[:, selected[owner_cols]]
                    block[:, angle_cols] = (block[:, angle_cols] + angle[:, None]) % (2*np.pi)
                else:
                    if len(owner_cols):
                        shift = jax.device_put(offsets[:, selected[owner_cols]], block.device)
                        block = block.at[:, owner_cols].add(shift)
                    if len(angle_cols):
                        delta = jax.device_put(angle[:, None], block.device)
                        block = block.at[:, angle_cols].set((block[:, angle_cols] + delta) % (2*np.pi))
                output = write(output, where[pos], block)
        return output

    def _ids(self, name, ids):
        ids = np.asarray(ids, np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.shape(name)[0]):
            raise IndexError(f'Invalid canonical row IDs for {name}')
        return ids

    def take_sharded(self, name, ids):
        """Route requested rows in order, padded to a multiple of the build mesh size."""
        return self._route(name, ids, columns=None)

    def take_columns(self, name, ids, columns):
        """Select fields on their producing device, then route padded rows in caller order."""
        columns = np.asarray(columns, dtype=np.intp)
        if (len(self.shape(name)) != 2 or columns.ndim != 1 or np.any(columns < 0)
                or np.any(columns >= self.shape(name)[1])):
            raise IndexError(f"Invalid columns for {name}")
        return self._route(name, ids, columns)

    def _route(self, name, ids, columns):
        ids = self._ids(name, ids)
        if self.mesh is None:
            return self._take_on_device(name, ids, None, columns)
        sharding = jax.sharding.NamedSharding(self.mesh, PartitionSpec(self.mesh.axis_names[0]))
        if len(ids) % self.mesh.size:
            pad = self.mesh.size - len(ids) % self.mesh.size
            ids = np.pad(ids, (0, pad), mode="edge")
        slices = np.split(ids, self.mesh.size)
        blocks = [self._take_on_device(name, local, d, columns)
                  for local, d in zip(slices, self.mesh.devices.flat, strict=True)]
        return jax.make_array_from_single_device_arrays((len(ids), *blocks[0].shape[1:]), sharding, blocks)

    def take(self, name, ids):
        ids = self._ids(name, ids)
        if self.mesh is None:
            return self._take_on_device(name, ids, None)
        if len(ids) % self.mesh.size:
            # The exact-length API is used for bounded sparse requests. Large
            # numerical batches use take_sharded and mask their last padded row.
            return self._take_on_device(name, ids, self.mesh.devices.flat[0])
        return self.take_sharded(name, ids)
