"""Evaluate the shared fitted metric and logical magnetic field in bounded batches."""
import jax
import jax.numpy as jnp
import numpy as np

from .jax_metric_evaluator import JaxMetricEvaluator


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

    def volume_derivatives(self, points):
        from .metric_derivatives import evaluate

        return evaluate(self, points, True, cache=self.derivative_batches)
