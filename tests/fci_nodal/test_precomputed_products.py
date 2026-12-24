"""Single-device products and prescribed wall forcing."""
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

from drbx.fci_nodal.drb import walls
from drbx.fci_nodal.drb.operator import WallData
from drbx.fci_nodal.drb.owner_operator import _diffusion_energy, _diffusion_fields
from drbx.fci_nodal.operators.parallel.case_sparse import stiffness_difference
from drbx.fci_nodal.operators.parallel.face_stencils import pack_wall_stencils
from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout
from drbx.fci_nodal.operators.parallel.owner_runtime import deposit, face_weights
from drbx.fci_nodal.operators.parallel.owner_sparse import LocalCSR
from tests.fci_nodal.support.backend import enable_x64


@pytest.mark.parametrize("coefficients, active", [
    (None, (0, 1, 2, 5)),
    ([0, 0, 0, 2, 3, 0], (3, 4)),
    ([0, 0, 0, 0, 2, 0], (4,)),
    ([1, 0, 2, 0, 3, 0], (0, 2, 4)),
    ([1, 2, 3, 4, 5, 6], tuple(range(6))),
    ([0] * 6, ()),
])
def test_perpendicular_diffusion_field_order_mass_and_wall_flux(coefficients, active):
    from drbx.fci_nodal.case._wall_data import D
    from drbx.fci_nodal.operators.perp.rhs_options import FIELD_NAMES, PerpendicularOptions

    opts = PerpendicularOptions(fields=FIELD_NAMES, diffusion_kinds=("neumann",)*5 + ("dirichlet",))
    with enable_x64():
        trace = jnp.eye(2, 5)
        w = SimpleNamespace(T=trace, Tc=trace, TT=trace.T, TcT=trace.T, Om=.3,
                            H=jnp.arange(1., 6.), Js=jnp.array([2., 3.]),
                            bn=jnp.ones(2), curvature_flux=jnp.zeros(2))
        d = jnp.asarray(D if coefficients is None else coefficients, dtype=float)
        pd = dict(inflow=jnp.zeros(2, bool), velocity=jnp.zeros((2, 2)),
                  ven=jnp.zeros(2), flux=jnp.arange(6.).reshape(2, 3))
        u = 1. + jnp.arange(30.).reshape(5, 6)
        bracket = jnp.ones_like(u)

        def rhs(coeff):
            fields = _diffusion_fields(coeff)
            params = SimpleNamespace(D=coeff, tau=1., rho_star=.1)
            plan = SimpleNamespace(opts=opts, params=params, wall_ops=w)
            energy = _diffusion_energy(u, lambda x: 2*x, fields)
            return walls.perpendicular_wall_rows(
                u, jnp.ones(5), plan, pd, bracket, jnp.zeros((5, 5)), energy, jnp.ones(5), fields)

        assert _diffusion_fields(d) == active
        actual = rhs(d)
        expected = bracket - 2*u * d / w.H[:, None]
        expected = expected.at[:2, :3].add(w.Om * w.Js[:, None] * pd["flux"] / w.H[:2, None])
        np.testing.assert_allclose(actual, expected, rtol=1e-14)
        if not active:
            _, tangent = jax.jvp(rhs, (d,), (jnp.ones(6),))
            np.testing.assert_allclose(tangent, -2*u/w.H[:, None], rtol=1e-14)


def test_packed_wall_traces_and_lift():
    device = jax.devices("cpu")[0]
    rng = np.random.default_rng(203)
    # Unequal widths, interleaved supports and a partially occupied final tile.
    a = np.zeros((100, 8))
    a[::2, :3] = rng.random((50, 3))
    a[1::2, 4:] = rng.random((50, 4))
    with enable_x64(), jax.default_device(device):
        trace = pack_wall_stencils(sparse.csr_matrix(a), device)
        assert trace is not None
        x = jnp.asarray(rng.standard_normal((8, 5)))
        y = jnp.asarray(rng.standard_normal((100, 5)))
        np.testing.assert_allclose(trace @ x, a @ x, atol=1e-13)
        np.testing.assert_allclose(trace.transpose_apply(y), a.T @ y, atol=1e-13)
        np.testing.assert_allclose(jax.vjp(lambda z: trace @ z, x)[1](y)[0], a.T @ y, atol=1e-13)
        assert pack_wall_stencils(sparse.eye(4, format="csr"), device) is None

        b = np.roll(a, 1, axis=0)
        right = pack_wall_stencils(sparse.csr_matrix(b), device)
        ell = jnp.linspace(.1, .8, len(a))
        mu = jnp.linspace(.2, 0., len(a))
        expected = (b.T - a.T) @ ((ell**2 / 8)[:, None] * (.5 * mu[:, None] * y))
        np.testing.assert_allclose(deposit(trace, right, face_weights(ell, mu), y), expected, atol=1e-13)


def test_stiffness_reuse_and_local_transpose():
    device = jax.devices("cpu")[0]
    mesh = jax.sharding.Mesh(np.array([device]), ("records",))
    common = sparse.csr_matrix([[2., -1., 0.], [0., 3., 0.], [1., 1., 1.]])
    full = sparse.csr_matrix([[2., 0., -1.], [0., 3., 0.], [1., 1., 1. + 1e-13]])
    with enable_x64(), jax.default_device(device):
        arrays = tuple(jnp.asarray(v[None]) for a in (common, common.T.tocsr())
                       for v in (a.data, a.indices, a.indptr))
        op = LocalCSR(arrays, mesh, 3, 3, (), 0)
        x = jnp.arange(18., dtype=jnp.float64).reshape(3, 6)
        np.testing.assert_allclose(op.transpose_apply(x), common.T @ x, atol=1e-14)
        for a in (full, common):
            delta = stiffness_difference(a, common, device)
            assert delta.nse == (a - common).nnz

            def apply(z):
                return op @ z + delta @ z

            np.testing.assert_allclose(apply(x), a @ x, rtol=1e-14)
            np.testing.assert_allclose(jax.vjp(apply, x)[1](x)[0], a.T @ x, rtol=1e-14)


def test_prescribed_wall_load_includes_only_native_fluxes():
    with enable_x64():
        rt = jnp.array([[1., 0., .25], [0., 1., .75]])
        lift = jnp.array([[1., 0.], [.25, .75]])
        plan = SimpleNamespace(
            q=dict(RT=rt, sg=jnp.array([1., -1., 1.]), mu=jnp.array([1., 2., .5])),
            endpoint=dict(weight=jnp.array([.1, -.2]), heat_lift=SimpleNamespace(
                transpose_apply=lambda v: lift.T @ v)),
            wall_ops=SimpleNamespace(H=jnp.array([.4, .8]), Js=jnp.ones(2)), chi=jnp.ones(6),
        )
        args = dict(wall_law="floating_wall", z_ext=jnp.ones((2, 3)))
        zero = walls.make_wall_data(plan, WallData(), **args).closure
        np.testing.assert_array_equal(zero.scalar_load, jnp.zeros((2, 3)))
        flux = jnp.array([[2., 99., 3.], [4., 99., 5.], [6., 99., 7.]])
        heat = jnp.array([11., 12.])
        expected = np.column_stack((rt @ (jnp.array([1., -2., .5]) * flux[:, 0]),
                                    lift.T @ (plan.endpoint["weight"] * heat),
                                    rt @ (jnp.array([1., -2., .5]) * flux[:, 2])))
        for amplitude in (.81, 1.16):
            residual = zero.residual._replace(q_flux=amplitude*flux, surface_heat=amplitude*heat)
            cl = walls.make_wall_data(plan, WallData(), residual=residual, **args).closure
            np.testing.assert_allclose(cl.scalar_load, amplitude*expected / plan.wall_ops.H[:, None])
            np.testing.assert_allclose(cl.scalar_load, amplitude*walls.scalar_wall_load(plan, flux, heat))


def test_prescribed_load_stays_on_owning_slabs():
    from drbx.fci_nodal.operators.parallel.owner_routes import pack_owner_csr

    devices = jax.devices("cpu")[:2]
    if len(devices) < 2:
        pytest.skip("Requires two CPU devices")
    mesh = jax.sharding.Mesh(np.asarray(devices), ("records",))
    nodes = LocalLayout.contiguous([0, 2, 4])

    def put(a):
        return nodes.put({0: a[:2], 1: a[2:]}, mesh)

    with enable_x64():
        # Each slab needs one remote wall value for its second row.
        lift = np.array([[1., 0., 0., 0.], [0., 1., .5, 0.],
                         [0., 0., 1., 0.], [.25, 0., 0., 1.]])
        rt = pack_owner_csr(mesh, nodes, nodes,
                            {0: sparse.csr_matrix(lift[:2]), 1: sparse.csr_matrix(lift[2:])})
        ones = put(np.ones(4))
        plan = SimpleNamespace(
            q=dict(RT=rt, sg=ones, mu=ones),
            endpoint=dict(weight=ones, heat_lift=SimpleNamespace(transpose_apply=lambda x: x)),
            wall_ops=SimpleNamespace(H=ones),
        )
        flux = np.arange(12.).reshape(4, 3)
        heat = np.arange(4.) + 1.
        load = walls.scalar_wall_load(plan, put(flux), put(heat))
        assert load.sharding.is_equivalent_to(ones.sharding, load.ndim)
        np.testing.assert_allclose(load, np.column_stack((lift @ flux[:, 0], heat, lift @ flux[:, 2])))


def test_shared_limiter_edges_preserve_separate_bounds_and_derivatives():
    from drbx.fci_nodal.drb import afc

    device = jax.devices("cpu")[0]
    mesh = jax.sharding.Mesh(np.array([device]), ("records",))
    nodes = LocalLayout.contiguous([0, 10])

    def graph(edges):
        i, j, v = edges
        a = np.diag(-np.ones(9), 1)
        a[i, j] = v
        a += a.T
        low = -np.minimum(a, 0.).sum(axis=1)
        a -= np.diag(a.sum(axis=1))
        return afc.build_owner_limiter_graph(mesh, nodes, {0: sparse.csr_matrix(a)},
                                             {0: (np.arange(len(i)), i, j, v)}, {0: low})

    def grouped(graph):
        from drbx.fci_nodal.drb.limiter_extrema import interval_indices

        columns, ptr = (np.asarray(a[0]) for a in graph.K.arrays[1:3])
        inverse, tables, levels = interval_indices(ptr, columns, graph.K.rows)
        return replace(graph, row=jnp.asarray(inverse[None]), interval_tables=jax.device_put(tables, device),
                       interval_levels=levels)

    # The last two edges have a different coefficient and a different endpoint.
    i = np.arange(8, dtype=np.int32)
    native = (i, i + 2, np.full(8, .25))
    heat = (i, i + 2, np.full(8, .25))
    heat[2][-1] = .125
    heat[1][-2] = 9
    assert afc.pack_shared_edges(native, (i, i + 2, np.ones(8)), 10, device) is None
    with enable_x64(), jax.default_device(device):
        g = graph(native)
        chi = jnp.array([1., 2., 3.])
        mass = jnp.linspace(.5, 2., 10)

        @jax.jit
        def run(g, h, x, pack):
            return afc.scalar_diffusion(g, h, x, chi, mass, common_stiffness=g.K @ x[:, [0, 2]],
                                        heat_stiffness=h.K @ x[:, 1:2], shared_edges=pack)

        rng = np.random.default_rng(31)
        direction = jnp.asarray(rng.normal(size=(10, 3)))
        for e in (heat, native):
            h = graph(e)
            left, right = grouped(g), grouped(h)
            pack = afc.pack_shared_edges(native, e, 10, device)
            assert len(pack[0][0]) == (8 if e is native else 6)
            spike = 1. + jnp.eye(10, 3, k=-6)
            smooth = 2. + .2 * direction
            for x in (jnp.ones((10, 3)), spike, smooth):
                ref, expected = run(g, h, x, None)
                value, stats = run(left, right, x, pack)
                routed, _ = run(left, right, x, None)
                np.testing.assert_allclose(routed, ref, atol=2e-14)
                np.testing.assert_allclose(value, ref, atol=2e-14)
                np.testing.assert_allclose(mass @ value, 0., atol=2e-14)
                assert jnp.min(x + .05*value) > 0
                for key in expected:
                    np.testing.assert_allclose(stats[key], expected[key], atol=2e-14)
                if x is spike:
                    assert jnp.all(stats["fraction_limited"] > 0)

            def derivatives(edges):
                def apply(u):
                    return run(left, right, u, edges)[0] if edges is not None else run(g, h, u, None)[0]

                return (jax.jvp(apply, (smooth,), (direction,))[1],
                        jax.vjp(apply, smooth)[1](direction)[0])

            np.testing.assert_allclose(derivatives(pack), derivatives(None), atol=2e-13)


@pytest.mark.parametrize("n", [16, 47, 48, 64, 96, 128])
def test_scalar_ring_derivatives_and_transposes(n):
    from drbx.fci_nodal.operators.perp.sbp_laplacian_apply import (
        _ring_derivatives, ring_derivative_matrices,
    )

    rng = np.random.default_rng(n)
    with enable_x64():
        matrices = ring_derivative_matrices(n)
        x = rng.standard_normal((2, 3, n, 1))
        x[0, 0, :, 0] = 1.
        x[0, 1, :, 0] = np.cos((n // 2) * np.arange(n) * (2 * np.pi / n))
        x = jnp.asarray(x)
        dx = jnp.asarray(rng.standard_normal(x.shape))
        weights = tuple(jnp.asarray(rng.standard_normal(x.shape)) for _ in range(2))

        def evaluate(pair):
            def action(u):
                return _ring_derivatives(u, n, pair)
            values, back = jax.vjp(action, x)
            return values, jax.jvp(action, (x,), (dx,))[1], back(weights)

        actual = evaluate(matrices)
        reference = evaluate(None)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True):
            np.testing.assert_allclose(a, b, atol=4e-13, rtol=2e-13)
        if n % 2 == 0:
            node, half = actual[0]
            np.testing.assert_allclose(node[0, 1], 0., atol=4e-13)
            np.testing.assert_allclose(half[0, 1], -n / 2 * x[0, 1], atol=4e-13, rtol=2e-13)


def test_ring_matrices_are_used_only_for_scalar_products():
    from drbx.fci_nodal.operators.perp.sbp_laplacian_apply import _ring_derivatives

    with enable_x64():
        # A distinguishable pair catches silent fallback to FFT for scalar solves.
        pair = (jnp.eye(16), -jnp.eye(16))
        x = jnp.arange(16.).reshape(1, 1, 16, 1)
        node, half = _ring_derivatives(x, 16, pair)
        np.testing.assert_array_equal(node, x)
        np.testing.assert_array_equal(half, -x)

        fields = jnp.concatenate((x, 2 * x, 3 * x, 4 * x), axis=-1)
        np.testing.assert_array_equal(_ring_derivatives(fields, 16, pair),
                                      _ring_derivatives(fields, 16, None))
