"""Backend helpers for nodal tests."""

from importlib import import_module


BACKEND_PACKAGE = 'drbx.fci_nodal'


def backend_module(name):
    return import_module(f'{BACKEND_PACKAGE}.{name}')


def enable_x64():
    """Return the float64 context manager on both supported JAX layouts."""
    import jax

    if hasattr(jax, 'enable_x64'):
        return jax.enable_x64()

    from jax.experimental import enable_x64 as legacy_enable_x64

    return legacy_enable_x64()
