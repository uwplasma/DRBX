"""Lifetime and placement of the single-controller nodal build mesh."""
from contextlib import contextmanager
from contextvars import ContextVar

import jax
import numpy as np
from jax.sharding import Mesh


_active = ContextVar("nodal_build_mesh", default=None)


def current_mesh():
    """Return the build mesh, or None in standalone evaluators and at runtime."""
    return _active.get()


@contextmanager
def build_mesh(devices):
    available = jax.local_devices(backend="cpu")
    if not 1 <= devices <= len(available):
        raise ValueError(f"Requested {devices} build devices, found {len(available)} local CPU devices")
    mesh = Mesh(np.asarray(available[:devices]), ("work",))
    token = _active.set(mesh)
    try:
        yield mesh
    finally:
        _active.reset(token)
