"""Conservative bounding-box queries on a static tile grid for sharded clipping."""

import jax
import jax.numpy as jnp
import numpy as np


class TileCandidates:
    """Index each tile centre once and apply the original closed-box predicate."""

    def __init__(self, bb0, bb1):
        bb0, bb1 = np.asarray(bb0), np.asarray(bb1)
        if bb0.shape != bb1.shape or bb0.ndim != 2 or bb0.shape[1] != 2 or not len(bb0):
            raise ValueError("Tile bounds must contain one pair of planar corners per tile")
        centre = .5 * (bb0 + bb1)
        bins = max(1, int(np.ceil(np.sqrt(len(bb0) / 8))))
        self.origin = centre.min(0)
        self.bins = bins
        self.scale = bins / np.maximum(centre.max(0) - self.origin, 1e-12)
        self.margin = .5 * (bb1 - bb0).max(0) + 1e-12
        cell = np.clip(((centre - self.origin) * self.scale).astype(int), 0, bins - 1)
        flat = cell[:, 0] * bins + cell[:, 1]
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=bins**2)
        offset = np.cumsum(counts) - counts
        slots = np.arange(len(order)) - offset[flat[order]]
        table = np.full((bins**2, counts.max()), len(bb0), dtype=np.int32)
        table[flat[order], slots] = order
        self.table = jnp.asarray(table)
        self.low = jnp.asarray(bb0)
        self.high = jnp.asarray(bb1)
        self.size = len(bb0)

    def query(self, low, high, capacity):
        """Return ascending tile IDs padded with zero, and the *unclipped* count."""
        begin = jnp.clip(jnp.floor((low - self.margin - self.origin) * self.scale),
                         0, self.bins - 1).astype(jnp.int32)
        end = jnp.clip(jnp.floor((high + self.margin - self.origin) * self.scale),
                       0, self.bins - 1).astype(jnp.int32)
        shape = end - begin + 1

        def scan_cell(index, state):
            ids, count = state
            cell = (begin[0] + index // shape[1]) * self.bins + begin[1] + index % shape[1]
            tiles = self.table[cell]
            valid = ((tiles < self.size) & jnp.all(self.high[tiles] >= low - 1e-13, axis=1)
                     & jnp.all(self.low[tiles] <= high + 1e-13, axis=1))
            slots = count + jnp.cumsum(valid, dtype=jnp.int32) - 1
            ids = ids.at[jnp.where(valid, slots, capacity)].set(tiles, mode="drop")
            return ids, count + jnp.sum(valid, dtype=jnp.int32)

        ids, count = jax.lax.fori_loop(0, shape[0] * shape[1], scan_cell,
                                       (jnp.full(capacity, self.size, jnp.int32), jnp.int32(0)))
        ids = jnp.sort(ids)
        return jnp.where(ids < self.size, ids, 0), count
