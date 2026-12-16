"""Evaluate the shared fitted metric and logical magnetic field in bounded batches."""
import jax
import jax.numpy as jnp
import numpy as np

from .jax_metric_evaluator import JaxMetricEvaluator


def unit_field_divergence(derivatives):
    """Evaluate div(B/|B|) for the fitted field, including its residual divergence."""
    return derivatives["divB"] / derivatives["M"] - derivatives["along_logmag"]


def evaluate_frozen_field(metric, table, points):
    position, jacobian = metric.position_and_jacobian(points)
    field = table.flux_density(points) / jnp.linalg.det(jacobian)[:, None]
    cartesian = jnp.einsum("pij,pj->pi", jacobian, field)
    return position, jacobian, field, jnp.linalg.norm(cartesian, axis=1)


class Evaluator:
    capacity = 512

    def __init__(self, metric, table, spec):
        self.filter_spec = spec
        self.metric, self.table = metric, table
        self.tables = (metric, table)
        self.derivative_batches = {}
        self.fn = jax.jit(lambda q: evaluate_frozen_field(metric, table, q))

    @classmethod
    def from_objects(cls, metric, table):
        return cls(JaxMetricEvaluator.from_metric_evaluator(metric), table.to_jax(), table.spec)

    def __call__(self, points):
        position = np.empty((len(points), 3))
        jacobian = np.empty((len(points), 3, 3))
        field = np.empty_like(position)
        magnitude = np.empty(len(points))
        for first in range(0, len(points), self.capacity):
            section = slice(first, first + self.capacity)
            q = np.asarray(points[section], dtype=float).copy()
            q[:, 1:] %= 2 * np.pi
            count = len(q)
            q = np.concatenate((q, np.repeat(q[-1:], self.capacity - count, axis=0)))
            for target, value in zip((position, jacobian, field, magnitude), self.fn(q), strict=True):
                target[section] = np.asarray(value)[:count]
        if (not all(np.isfinite(a).all() for a in (position, jacobian, field, magnitude))
                or np.any(np.linalg.det(jacobian) <= 0) or np.any(magnitude <= 0)):
            raise ValueError("Invalid frozen field or metric")
        return field, magnitude, jacobian, position

    def derivatives(self, points):
        from .metric_derivatives import evaluate

        return evaluate(self, points, cache=self.derivative_batches)

    def direction(self, points, mesh):
        """Retain the unit contravariant field on the mesh for wall construction."""
        from jax.sharding import NamedSharding, PartitionSpec as P

        axis, = mesh.axis_names
        spec = P(axis)
        split = NamedSharding(mesh, spec)
        def unit(q):
            q = q.at[:,1:].set(q[:,1:] % (2*jnp.pi))
            pos, jac, field, magnitude = evaluate_frozen_field(self.metric,self.table,q)
            valid = (jnp.all(jnp.isfinite(pos)) & jnp.all(jnp.isfinite(jac)) &
                     jnp.all(jnp.linalg.det(jac) > 0) & jnp.all(jnp.isfinite(field)) &
                     jnp.all(jnp.isfinite(magnitude)) & jnp.all(magnitude > 0))
            return field / magnitude[:, None], jax.lax.pmin(valid.astype(jnp.int32), axis)
        run = jax.jit(jax.shard_map(unit, mesh=mesh, in_specs=spec, out_specs=(spec,P())))
        width = self.capacity * mesh.size
        tiles, checks = [], []
        for start in range(0, len(points), width):
            q = points[start:start+width]
            placed = jax.device_put(np.pad(q, ((0, width-len(q)),(0,0)), mode="edge"), split)
            b, valid = run(placed)
            tiles.append(b)
            checks.append(valid)
        if not all(map(bool, checks)):
            raise ValueError("Invalid frozen field or metric")
        return jnp.concatenate(tiles)[:len(points)]

    def volume_derivatives(self, points):
        from .metric_derivatives import evaluate

        return evaluate(self, points, True, cache=self.derivative_batches)
