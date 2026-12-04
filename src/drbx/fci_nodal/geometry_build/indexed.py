"""Canonical face and wall rows on the build owner, with lazy field-period copies."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np


class IndexedGeometry:
    """Polygon rows followed by source-plane, field-period and triangle order."""

    def __init__(self, options, plane_nodes, polygon_faces, wall, source_faces):
        self.wall = np.asarray(wall)
        self._polygon = np.asarray(polygon_faces)
        self._source = tuple(source_faces)
        self._planes = options.planes
        self._copies = options.field_periods if options.symmetry == 'nfp' else 1
        self._period_angle = 2 * np.pi / options.field_periods
        self._plane_nodes = plane_nodes
        if len(self._source) * self._copies != self._planes:
            raise ValueError('Missing independent source planes')
        for rows, width in [(self.wall, 10), (self._polygon, 11),
                            *((plane, 11) for plane in self._source)]:
            if rows.ndim != 2 or rows.shape[1] != width or rows.dtype != np.float64:
                raise ValueError(f'Expected float64 geometry rows with {width} columns')
        counts = np.asarray([len(plane) for plane in self._source], dtype=np.int64)
        self._starts = len(self._polygon) + np.r_[0, np.cumsum(self._copies * counts)]
        total = int(self._starts[-1])
        self.info = dict(N=options.resolution, E=self._planes, P=plane_nodes,
                         NN=plane_nodes * self._planes)
        self.source_geometry = dict(symmetry=options.symmetry, field_periods=options.field_periods,
                                    field_filter=asdict(options.field_filter))
        self.entries = dict(faces=dict(shape=(total, 11), dtype='float64'),
                            wall=dict(shape=self.wall.shape, dtype='float64'),
                            face_splice_provenance=dict(shape=(total,), dtype='uint8'))

    def shape(self, name):
        return self.entries[name]['shape']

    def ranges(self, name, rows=32000):
        if rows <= 0:
            raise ValueError('Geometry chunk size must be positive')
        count = self.shape(name)[0]
        for lo in range(0, count, rows):
            yield lo, min(lo + rows, count)

    def read(self, name, lo, hi):
        if not 0 <= lo <= hi <= self.shape(name)[0]:
            raise IndexError((name, lo, hi))
        if name == 'wall':
            return self.wall[lo:hi]
        if name == 'faces' and hi <= len(self._polygon):
            return self._polygon[lo:hi]
        return self.take(name, np.arange(lo, hi, dtype=np.int64))

    def take(self, name, ids):
        ids = np.asarray(ids, np.int64)
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= self.shape(name)[0]):
            raise IndexError(f'Invalid canonical row IDs for {name}')
        if name == 'wall':
            return self.wall[ids]
        polygon = ids < len(self._polygon)
        if name == 'face_splice_provenance':
            return (~polygon).astype(np.uint8)
        faces = np.empty((len(ids), 11))
        faces[polygon] = self._polygon[ids[polygon]]
        source = np.searchsorted(self._starts, ids, side='right') - 1
        for k in np.unique(source[~polygon]):
            where = np.flatnonzero(source == k)
            copy, row = np.divmod(ids[where] - self._starts[k], len(self._source[k]))
            actual = k + copy * len(self._source)
            block = self._source[k][row]
            block[:, 0] += actual * self._plane_nodes
            block[:, 1] += ((actual + 1) % self._planes) * self._plane_nodes
            block[:, 4] = (block[:, 4] + copy * self._period_angle) % (2 * np.pi)
            faces[where] = block
        return faces
