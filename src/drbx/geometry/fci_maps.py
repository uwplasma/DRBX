from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class FciMaps:
    """Forward/backward traced-field-line maps in logical index coordinates."""

    forward_x: jnp.ndarray
    forward_z: jnp.ndarray
    backward_x: jnp.ndarray
    backward_z: jnp.ndarray
    forward_boundary: jnp.ndarray
    backward_boundary: jnp.ndarray
    dphi: float

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.forward_x.shape)


def identity_fci_maps(*, nx: int, ny: int, nz: int, dphi: float = 1.0) -> FciMaps:
    """Build maps whose field lines connect to the same `(x,z)` point."""

    x = jnp.arange(nx, dtype=jnp.float64)[:, None, None]
    z = jnp.arange(nz, dtype=jnp.float64)[None, None, :]
    forward_x = jnp.broadcast_to(x, (nx, ny, nz))
    forward_z = jnp.broadcast_to(z, (nx, ny, nz))
    boundary = jnp.zeros((nx, ny, nz), dtype=bool)
    return FciMaps(
        forward_x=forward_x,
        forward_z=forward_z,
        backward_x=forward_x,
        backward_z=forward_z,
        forward_boundary=boundary,
        backward_boundary=boundary,
        dphi=float(dphi),
    )

