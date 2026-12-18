"""Equivalence of precomputed and factored wall operators on unequal plane blocks."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor

from drbx.fci_nodal.operators.parallel import record_runtime as records
from drbx.fci_nodal.operators.parallel.owner_sparse import OwnedSolve
from drbx.fci_nodal.operators.parallel.wall_correction import pack_wall_correction
from tests.fci_nodal.support.backend import enable_x64


def wall_inputs():
    # Permute the live rows, leave one interior row and pad the second plane.
    ids = np.array([[3, 0], [2, 0]], np.int32)
    valid = np.array([[True, True], [True, False]])
    support = np.array([True, False, True, True])
    lu, pivots = lu_factor(np.array([[2., .2], [.2, 1.]]))
    blocks = (ids, np.stack([lu, np.diag([3., 1.])]),
              np.stack([pivots, pivots]), valid, support)
    trace = sparse.csr_matrix([[.4, 0., 0., .6], [.9, 0., 0., .1], [0., 0., 1., 0.]])
    signed = np.array([1., -.5, .3])
    coupling = sparse.csr_matrix(np.random.default_rng(23).normal(size=(4, 4)))
    return blocks, trace, signed, coupling


def test_wall_correction_actions():
    blocks, trace, signed, coupling = wall_inputs()
    device = jax.devices("cpu")[0]
    mesh = jax.sharding.Mesh(np.array([device]), ("records",))
    with enable_x64(), jax.default_device(device):
        packed = pack_wall_correction(blocks, trace, signed, coupling, device)
        arrays = tuple(jnp.asarray(a[None]) for a in blocks[:4]) + (jnp.asarray(blocks[4]),)
        c, r = jnp.asarray(coupling.toarray()), jnp.asarray(trace.toarray())
        p = dict(blocks=OwnedSolve(arrays, mesh, 4), C=c, CT=c.T, R=r, RT=r.T,
                 H=jnp.array([.4, .5, .6, .7]), mu=jnp.abs(signed), sg=jnp.sign(signed))
        fast = dict(p, wall_correction=packed)
        x, y = jnp.asarray(np.random.default_rng(57).normal(size=(2, 4, 6)))
        bulk = c @ x
        ref, ion = records.corrected_with_traces(p, bulk, x, need_ion=True)
        actual, gradient = records.corrected_with_traces(fast, bulk, x, need_ion=True)
        np.testing.assert_allclose(gradient[:, :4], r @ x[:, :4])
        adjoint = records.bw_transpose(fast, c.T, y)

        def apply(z):
            return records.bw_action(fast, c, z)

        for lhs, rhs in [
            (actual, ref), (gradient, ion), (apply(x), ref),
            (adjoint, records.bw_transpose(p, c.T, y)),
            (jnp.vdot(ref, y), jnp.vdot(x, adjoint)),
            (jax.vjp(apply, x)[1](y)[0], adjoint),
            (jax.jvp(apply, (x,), (y,))[1], apply(y)),
        ]:
            np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)


def test_wall_correction_requires_disjoint_support():
    blocks, trace, signed, coupling = wall_inputs()
    device = jax.devices("cpu")[0]
    for column in (1, 2):  # interior node or node on the other plane
        mixed = trace.toarray()
        mixed[0, column] = .25
        assert pack_wall_correction(blocks, sparse.csr_matrix(mixed), signed, coupling, device) is None


def test_floating_ion_gradient_pivoting_and_state_derivatives():
    blocks, trace, signed, coupling = wall_inputs()
    device = jax.devices("cpu")[0]
    mesh = jax.sharding.Mesh(np.array([device]), ("records",))
    ids, lu, pivots, valid, support = blocks
    lu[0], pivots[0] = lu_factor(np.array([[.25, .4], [.4, 1.]]))
    assert pivots[0, 0] == 1
    with enable_x64(), jax.default_device(device):
        wall = pack_wall_correction(blocks, trace, signed, coupling, device, need_ion=True)
        assert wall.ion_inverse is not None
        np.testing.assert_array_equal(wall.ion_inverse[1, 1], 0.)
        arrays = tuple(jnp.asarray(a[None]) for a in blocks[:4]) + (jnp.asarray(support),)
        p = dict(blocks=OwnedSolve(arrays, mesh, 4), R=jnp.asarray(trace.toarray()), H=jnp.ones(4))
        x, dx = jnp.asarray(np.random.default_rng(42).normal(size=(2, 4, 6)))

        def gradient(w, u):
            return records.corrected_with_traces(dict(p, wall_correction=w), u, u, need_ion=True)[1][:, 4]

        def probe(w):
            def apply(u):
                return gradient(w, u)
            value, tangent = jax.jvp(apply, (x,), (dx,))
            return value, tangent, jax.vjp(apply, x)[1](jnp.arange(len(value), dtype=x.dtype))[0]

        for actual, ref in zip(probe(wall), probe(wall._replace(ion_inverse=None)), strict=True):
            np.testing.assert_allclose(actual, ref, rtol=2e-13, atol=2e-13)
        assert pack_wall_correction(blocks, trace, signed, coupling, device).ion_inverse is None
        lu[0] = np.diag([1.e-10, 1.])
        pivots[0] = [0, 1]
        assert pack_wall_correction(blocks, trace, signed, coupling, device, need_ion=True).ion_inverse is None


def test_ion_sensitivity_uses_lu_branch_at_sound_speed():
    from drbx.fci_nodal.operators.parallel.wall_correction import _apply_inverse

    with enable_x64():
        lu = jnp.ones((1, 1, 1))
        pivots = jnp.zeros((1, 1), dtype=jnp.int32)
        # Model a one-ULP difference between the two orders of evaluation.
        inverse = jnp.nextafter(lu, 2 * lu)

        def arrival(x):
            v = _apply_inverse(inverse, lu, pivots, x)
            return jnp.where(v > 1., v, 1.)

        assert bool(jnp.all(arrival(lu) > 1.))
        value, tangent = jax.jvp(arrival, (lu,), (lu,))
        np.testing.assert_array_equal(value, lu)
        np.testing.assert_array_equal(tangent, 0.)
        np.testing.assert_array_equal(jax.vjp(arrival, lu)[1](lu)[0], 0.)
