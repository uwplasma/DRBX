"""Input placement for single-process multi-device tests."""

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def stack_on_devices(shards, devices):
    """Stack equal-shaped local inputs along the leading pmap axis."""
    sharding = NamedSharding(Mesh(devices, ("shard",)), PartitionSpec("shard"))
    buffers = [
        jax.device_put(shard[None], device)
        for shard, device in zip(shards, devices, strict=True)
    ]
    shape = (len(shards), *shards[0].shape)
    return jax.make_array_from_single_device_arrays(shape, sharding, buffers)
