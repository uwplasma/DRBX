"""Distribute toroidal coil-field interpolation tables and route bounded query batches."""
from functools import partial
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from .compact_toroidal import COMPACT_HERMITE_CONTINUITY
from .jax_magnetic_field_evaluator import JaxComponentSplineBFieldEvaluator


class BuildCoilField:
    """One toroidal interval and its periodic interpolation halo per build device."""

    def __init__(self, field, mesh):
        axis, = mesh.axis_names
        lanes = mesh.size
        nphi = len(field.phi)
        width = (nphi + lanes - 1) // lanes
        halo = COMPACT_HERMITE_CONTINUITY.get(field.toroidal_method, 1) + 1
        local = width + 2 * halo
        self.sharding = NamedSharding(mesh, P(axis))
        self.mesh = mesh
        tables = []
        for component in field._coefficients:
            pieces = []
            for i, device in enumerate(mesh.devices.flat):
                planes = (i * width + np.arange(-halo, width + halo)) % nphi
                pieces.append(jax.device_put(component[planes], device))
            shape = (lanes * local, *component.shape[1:])
            tables.append(jax.make_array_from_single_device_arrays(shape, self.sharding, pieces))
        self.tables = tuple(tables)
        phi0, period, dphi = float(field.phi[0]), field.period, field._dphi
        r0, r1 = map(float, field.R[[0, -1]])
        z0, z1 = map(float, field.Z[[0, -1]])
        dr, dz, pad = field._dR, field._dZ, field._pad
        toroidal, method = field.toroidal_method, field.method

        def coordinates(points, cylindrical):
            if cylindrical:
                radius, angle = points[:, 0], points[:, 1]
            else:
                radius = jnp.hypot(points[:, 0], points[:, 1])
                angle = jnp.arctan2(points[:, 1], points[:, 0])
            wrapped = phi0 + jnp.mod(angle - phi0, period)
            phi = jnp.mod((wrapped - phi0) / dphi, nphi)
            dest = jnp.floor(phi).astype(jnp.int32) // width
            local_phi = phi - dest * width + halo
            z = points[:, 2]
            coords = jnp.stack((local_phi, (z-z0)/dz + pad, (radius-r0)/dr + pad), axis=-1)
            valid = (radius > 0) & (radius >= r0) & (radius <= r1) & (z >= z0) & (z <= z1)
            return dest, coords, angle, valid

        def capacity(points, cylindrical):
            dest, _, _, valid = coordinates(points, cylindrical)
            return (jax.lax.pmax(jnp.max(jnp.bincount(dest, length=lanes)), axis),
                    jax.lax.pmin(jnp.all(valid).astype(jnp.int32), axis))

        def exchange(points, coeffs, capacity, cylindrical):
            dest, coords, angle, _ = coordinates(points, cylindrical)
            sorted_ids = jnp.argsort(dest, stable=True)
            counts = jnp.bincount(dest, length=lanes)
            first = jnp.cumsum(counts) - counts
            sorted_dest = dest[sorted_ids]
            slot = jnp.arange(len(points)) - first[sorted_dest]
            send = jnp.zeros((lanes, capacity, 3), points.dtype).at[sorted_dest, slot].set(coords[sorted_ids])
            requests = jax.lax.all_to_all(send, axis, 0, 0)
            view = SimpleNamespace(coefficients=coeffs, toroidal_method=toroidal, method=method)
            value = JaxComponentSplineBFieldEvaluator._interpolate(view, requests.reshape(-1, 3))
            returned = jax.lax.all_to_all(value.reshape(requests.shape), axis, 0, 0)
            local = jnp.zeros_like(points).at[sorted_ids].set(returned[sorted_dest, slot])
            if cylindrical:
                return local
            br, bp, bz = local.T
            c, s = jnp.cos(angle), jnp.sin(angle)
            return jnp.stack((br*c-bp*s, br*s+bp*c, bz), axis=-1)

        self._capacity = {
            mode: jax.jit(jax.shard_map(partial(capacity, cylindrical=mode), mesh=mesh,
                                        in_specs=P(axis), out_specs=(P(), P())))
            for mode in (False, True)
        }
        self._exchange = {}
        self._make_exchange = lambda size, mode: jax.jit(jax.shard_map(
            partial(exchange, capacity=size, cylindrical=mode), mesh=mesh, in_specs=(P(axis), (P(axis),)*3),
            out_specs=P(axis)))

    def __call__(self, points):
        return self._evaluate(points, False)

    def evaluate_cylindrical(self, points):
        """Return cylindrical components at partitioned (R, phi, Z) query points."""
        return self._evaluate(points, True)

    def _evaluate(self, points, cylindrical):
        count, valid = self._capacity[cylindrical](points)
        if not bool(valid):
            raise ValueError("Magnetic field query lies outside the source grid")
        capacity = 1 << (int(count) - 1).bit_length()
        key = capacity, cylindrical
        if key not in self._exchange:
            self._exchange[key] = self._make_exchange(*key)
        return self._exchange[key](points, self.tables)


class BuildFieldSampler:
    """Evaluate shared metric and distributed raw field in logical coordinates."""

    def __init__(self, metric, field, mesh):
        from .jax_metric_evaluator import JaxMetricEvaluator

        self.coils = BuildCoilField(field, mesh)
        self.mesh = mesh
        self.metric = JaxMetricEvaluator.from_metric_evaluator(metric)
        axis, = mesh.axis_names
        self.geometry = jax.jit(jax.shard_map(
            self.metric.position_and_jacobian, mesh=mesh, in_specs=P(axis), out_specs=(P(axis), P(axis))))

    def column_kernel(self, spec):
        ns, modes = spec.samples_per_period, spec.max_harmonic_per_period
        mesh = self.mesh
        axis, = mesh.axis_names

        def points(columns):
            eta = jnp.arange(ns) * (spec.period / ns)
            u, theta = columns.T
            return jnp.stack((jnp.repeat(u, ns), jnp.repeat(theta, ns), jnp.tile(eta, len(u))), axis=1)

        def project(jacobian, b):
            flux = jnp.linalg.det(jacobian)[:, None] * jnp.linalg.solve(jacobian, b[..., None])[..., 0]
            spectrum = jnp.fft.rfft(flux.reshape(-1, ns, 3), axis=1)[:, :modes+1] / ns
            cosine = (2 * spectrum.real).at[:, 0].set(spectrum[:, 0].real)
            sine = -2 * spectrum[:, 1:].imag
            if 2 * modes == ns:
                cosine = cosine.at[:, -1].set(spectrum[:, -1].real)
                sine = sine.at[:, -1].set(0.)
            return jnp.concatenate((cosine, sine), axis=1)

        points = jax.jit(jax.shard_map(points, mesh=mesh, in_specs=P(axis), out_specs=P(axis)))
        project = jax.jit(jax.shard_map(project, mesh=mesh, in_specs=(P(axis), P(axis)), out_specs=P(axis)))

        def evaluate(columns):
            position, jacobian = self.geometry(points(columns))
            return project(jacobian, self.coils(position))
        return evaluate

    def coefficients(self, columns, spec):
        """Return one harmonic vector per requested column, in canonical order."""
        size = max(128, self.mesh.size * 4)
        size = ((size + self.mesh.size - 1) // self.mesh.size) * self.mesh.size
        evaluate = self.column_kernel(spec)
        # Each fixed-capacity block contains whole Fourier columns.
        result = []
        for start in range(0, len(columns), size):
            tile = columns[start:start + size]
            count = len(tile)
            tile = np.pad(tile, ((0, size - count), (0, 0)), mode="edge")
            result.append(evaluate(jax.device_put(tile, self.coils.sharding)))
        if not result:
            raise ValueError("At least one field column is required")
        return jnp.concatenate(result)[:len(columns)]
