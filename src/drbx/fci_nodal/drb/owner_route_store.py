"""Device placement for addressable owner arrays."""
import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


def addressable(mesh):
    return [(i,d) for i,d in enumerate(mesh.devices.flat) if d.process_index==jax.process_index()]


def replicate(mesh, value):
    return jax.make_array_from_process_local_data(NamedSharding(mesh,P()),np.asarray(value))
