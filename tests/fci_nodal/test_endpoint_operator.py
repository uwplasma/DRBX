"""Endpoint transfer, weak work, and the case-local heat limiter."""
import numpy as np
from scipy import sparse

from drbx.fci_nodal.operator_build.parallel.endpoint import (
    endpoint_forms, mapped_gradient, quadrature_points, surface_trace,
)
from drbx.fci_nodal.operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout


def test_endpoint_weak_work_and_wall_heat_balance():
    layout = build_zernike_core_ring_layout(16, n_eta=8)
    sites = quadrature_points(layout)
    weight = np.sin(sites[:, 1]) * np.cos(sites[:, 2])
    trace = surface_trace(layout, sites)
    area = np.broadcast_to(layout.wxy, (layout.n_eta, layout.P)).copy()
    jac = np.ones_like(area)
    direction = np.broadcast_to([.1, .2, 1.], (*area.shape, 3))
    S = mapped_gradient(layout, area, jac, direction, np.zeros(area.size), trace, weight)
    rng = np.random.default_rng(11)
    p, j = rng.normal(size=(2, area.size))
    jw = rng.normal(size=len(weight))
    np.testing.assert_allclose(trace @ np.ones(area.size), 1., atol=3e-14)
    np.testing.assert_allclose(S @ np.ones(area.size), 0., atol=2e-12)
    np.testing.assert_allclose(j @ (S @ p) + p @ (trace.T @ (weight*jw) - S.T @ j),
                               (trace @ p) @ (weight*jw), rtol=1e-12)

    # Two opposite-sign hits exercise fewer than four neighbours per sign.
    hit = sites[[0, 40]].copy()
    ring = layout.blocks[-1]
    columns = [layout.P-ring.N,layout.P-ring.N+2]
    feet = sparse.csr_matrix((np.ones(2), (np.arange(2), columns)),shape=(2,area.size))
    leg = np.array([.2,-.1])
    cut, lift, traction, aw = endpoint_forms(layout, hit, feet, leg, np.ones(2),np.ones(2),
                                            hit, np.array([.1,-.3]))
    np.testing.assert_allclose(cut @ np.ones(area.size), 0., atol=1e-13)
    assert p @ (cut @ p) >= 0.
    np.testing.assert_allclose(lift @ np.ones(area.size), 1.)
    np.testing.assert_allclose(traction @ np.ones(area.size), aw)


def test_scalar_limiter_uses_the_stiffness_of_each_field():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from types import SimpleNamespace
    from drbx.fci_nodal.drb import afc
    from drbx.fci_nodal.drb.owner_operator import owner_timestep
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    mesh = Mesh(np.array(jax.devices('cpu')[:1]), ('records',))
    nodes = LocalLayout(4, 4, 1, {0: np.arange(4, dtype=np.int32)})
    stiffness = sparse.csr_matrix([[1., -2., 1., 0.], [-2., 2., 0., 0.],
                                   [1., 0., 1., -2.], [0., 0., -2., 2.]])

    def graph(scale):
        edge = tuple(np.array([i]) for i in (0, 0, 2, float(scale)))
        return afc.build_owner_limiter_graph(mesh, nodes, {0: scale*stiffness},
                                             {0: edge}, {0: np.full(4, 2.*scale)})

    native, heat = graph(1), graph(5)
    chi = jnp.array([1., 2., 3.])
    mass = nodes.put({0: np.array([1., 2., 3., 4.])}, mesh)
    state = nodes.put({0: np.tile([0., 1., 2., 3.], (3, 1)).T}, mesh)
    rhs, stats = afc.scalar_diffusion(native, heat, state, chi, mass)
    q = dict(dirichlet_row_abs_sum=jnp.ones(4), dirichlet_mass=jnp.ones(4))
    bounds, dt = owner_timestep(SimpleNamespace(plan=SimpleNamespace(
        afc=native, electron_afc=heat, chi=jnp.r_[chi, 1., 1., 1.], wall_ops=SimpleNamespace(H=mass), q=q)))
    np.testing.assert_allclose(bounds['bounds_n_Te_Ti'], [.5, .05, 1/6])
    np.testing.assert_allclose(bounds['bounds_Vi_Ve'], [2., 2.])
    np.testing.assert_allclose(dt, .045)
    np.testing.assert_allclose(rhs[:, 1], 10*rhs[:, 0], atol=2e-6)
    np.testing.assert_allclose(rhs[:, 2], 3*rhs[:, 0], atol=2e-6)
    assert rhs[0, 0] >= 0
    assert np.max(np.abs(rhs[:, 0])) > 0
    np.testing.assert_allclose(mass @ rhs, 0., atol=2e-6)
    assert np.asarray(state+dt*rhs).min() >= 0
    assert stats['alpha_min'].shape == (3,)


def test_grouped_extrema_preserve_neighbours_and_derivatives_at_ties():
    import jax
    import jax.numpy as jnp
    from drbx.fci_nodal.drb.limiter_extrema import csr_extrema, interval_extrema, interval_indices

    # Odd field width, a gap, an empty row, and several equal minima and maxima.
    ptr = np.array([0, 7, 7, 11], dtype=np.int32)
    columns = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1, 3, 6], dtype=np.int32)
    rows = np.repeat(np.arange(3), np.diff(ptr))
    compact, slots, levels = interval_indices(ptr, columns, 7)
    owner = jnp.array([[2.], [1.], [3.]])
    neighbours = jnp.array([[1.], [1.], [3.], [2.], [3.], [1.], [1.]])
    ref = lambda u,v: csr_extrema(u,v,rows,columns)
    actual = lambda u,v: interval_extrema(u,v,compact,slots,ptr,columns,levels)
    args = (owner, neighbours)
    directions = (owner + 1, jnp.arange(7.)[:,None])
    for a,b in zip(jax.tree.leaves(jax.jvp(actual,args,directions)),
                   jax.tree.leaves(jax.jvp(ref,args,directions)),strict=True):
        np.testing.assert_array_equal(a,b)
    _, pullback = jax.vjp(actual,*args)
    _, reference_pullback = jax.vjp(ref,*args)
    for a,b in zip(pullback((owner,owner+1)),reference_pullback((owner,owner+1)),strict=True):
        np.testing.assert_array_equal(a,b)


def test_grouped_extrema_restore_row_order_and_keep_empty_neighbourhoods():
    import jax
    import jax.numpy as jnp
    from drbx.fci_nodal.drb.limiter_extrema import csr_extrema, interval_extrema, interval_indices

    rng = np.random.default_rng(17)
    # Cross a load-time chunk boundary, with unsorted row lengths and odd field width.
    n = 1033
    counts = rng.choice([0, 1, 2, 5, 13, 31], size=n)
    counts[:1024] = 0
    ptr = np.r_[0, counts.cumsum()].astype(np.int32)
    col = np.concatenate([np.sort(rng.choice(n, k, replace=False)) for k in counts]).astype(np.int32)
    inverse, tables, levels = interval_indices(ptr, col, n)
    assert len(tables) > 1
    u = jnp.asarray(rng.normal(size=(n, 2)))
    rows = np.repeat(np.arange(n), counts)
    actual = jax.jit(interval_extrema, static_argnums=6)(u, u, inverse, tables, ptr, col, levels)
    expected = csr_extrema(u, u, rows, col)
    np.testing.assert_array_equal(actual, expected)
