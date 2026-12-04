from .runtime import configure_jax_runtime

# Configure the default precision/cache policy as early as possible so user
# imports that touch JAX arrays through drbx keep the requested dtype.
configure_jax_runtime()

import jax  # after configure_jax_runtime: it must set XLA_FLAGS before jax is imported

if not hasattr(jax, "shard_map"):  # jax < 0.6.1: experimental API, where check_vma was called check_rep
    from jax.experimental.shard_map import shard_map as _shard_map

    jax.shard_map = lambda f, *, check_vma=True, **kw: _shard_map(f, check_rep=check_vma, **kw)


from .config.boutinp import BoutConfig, NumericResolver, ROOT_SECTION, load_bout_input, parse_bout_input
from .config.normalization import MetricPolicy, ModelNormalization

def run(deck, **kwargs):
    """Run a TOML deck (path or dict) like ``drbx run``; see :func:`drbx.deck.run`."""

    from .deck import run as _run

    return _run(deck, **kwargs)


__all__ = [
    "run",
    "BoutConfig",
    "MetricPolicy",
    "ModelNormalization",
    "NumericResolver",
    "ROOT_SECTION",
    "load_bout_input",
    "parse_bout_input",
]

__version__ = "2.2.0"
