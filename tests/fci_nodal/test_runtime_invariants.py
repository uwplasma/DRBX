"""Small scheme-locked runtime checks."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

def test_supported_operator_options(runtime_module):
    RuntimeOptions = runtime_module().RuntimeOptions

    options = RuntimeOptions()
    assert (options.tau, options.mu) == (1., 1836.)

    for name, alternatives in {
        'tau': (0.,),
        'mu': (1.,),
    }.items():
        for value in alternatives:
            with pytest.raises(ValueError, match='Supported model parameters require tau=1 and mu=1836'):
                replace(options, **{name: value})


def test_ssprk3_observes_each_new_state_once(runtime_module):
    step = runtime_module("drb.stepper").ssprk3_step
    seen = []
    u, _, _ = step(lambda u, t: (1., None), 1., 0., 1., prepare=lambda t: t,
                   project=lambda u, t: u, observe=seen.append, m0=0.)
    assert seen == [2., 1.5, u]


def test_ssprk3_scalar_third_order(runtime_module):
    import math

    step = runtime_module('drb.stepper').ssprk3_step

    errors = []
    for steps in (8, 16, 32, 64):
        u, h, initial = 1., 1. / steps, 0.
        for k in range(steps):
            u, _, initial = step(lambda u, t: (-u, None), u, k*h, h,
                                 prepare=lambda t: t, project=lambda u, t: u,
                                 observe=lambda u: None, m0=initial)
        errors.append(abs(u-math.exp(-1.)))
    orders = [math.log2(coarse/fine) for coarse, fine in zip(errors, errors[1:])]
    print(f'SSPRK3 errors {errors}, orders {orders}')
    assert all(2.95 < order < 3.15 for order in orders)


def test_parallel_divergence_wall_balance(runtime_module):
    import jax.numpy as jnp
    import numpy as np

    transport = runtime_module('drb.endpoint').transport

    class Matrix:
        def __init__(self, values):
            self.values = values

        def __matmul__(self, x):
            return self.values @ x

        def transpose_apply(self, x):
            return self.values.T @ x

    H = jnp.array([1., 2., 4.])
    C = jnp.array([[-1., 1., 0.], [0., -2., 2.], [1., 0., -1.]])
    R = jnp.array([[.75, .25, 0.], [0., .5, .5]])
    mu, sg = jnp.array([.5, 1.5]), jnp.array([-1., 1.])
    n, vi, ve = jnp.array([[1., 2., 4.], [2., 2., 4.], [.5, 1., 2.]])
    gn, gvi, gve = jnp.array([[1., 2.], [2., 4.], [.5, 2.]])
    port = dict(gradient=Matrix(C), trace=Matrix(R), weight=mu*sg)
    U = jnp.column_stack([n,jnp.ones(3),jnp.ones(3),vi,ve,jnp.zeros(3)])
    g = jnp.column_stack([gn,jnp.ones(2),jnp.ones(2),gvi,gve,jnp.zeros(2)])
    jw = gn*(gvi-gve)
    center = transport(port,U,g,jw,jnp.ones(3),H,n,1.,1836.)
    # Zero Omega removes its transport. B²/n = 1 extracts the current
    # divergence from the Omega row, and the density row is -D(n Ve).
    volume = H@jnp.column_stack([-center[:,0],center[:,5]])
    wall = (mu*sg)@jnp.column_stack([gn*gve,jw])
    np.testing.assert_array_equal(np.asarray(volume), np.asarray(wall))
    print(f'Weighted parallel divergence and signed wall flux {np.asarray(wall).tolist()}')


def test_wall_laws_conductor_limit(runtime_module):
    import jax
    import jax.numpy as jnp
    import numpy as np

    RuntimeOptions = runtime_module().RuntimeOptions
    walls = runtime_module('drb.walls')
    Closure, Residual = walls.Closure, walls.Residual
    perpendicular_wall_relations = walls.perpendicular_wall_relations
    wall_state = runtime_module("drb.endpoint").wall_state

    E, N = 4, 4
    count = E*N
    U = jnp.tile(jnp.array([1., 1., 1., 0., 0., 0.]), (count, 1))
    T = jnp.eye(count)
    R = T[jnp.array([0, count-1])]
    sg = jnp.array([1., -1.])
    bn = jnp.tile(sg,count//2)
    q = dict(R=R, C=jnp.zeros_like(T), H=jnp.ones(count), leg=.5*sg, sg=sg,
             blocks=lambda H, rhs: rhs/H[:, None])
    wall = SimpleNamespace(T=T, gi=1., Js=jnp.ones(count), hw=jnp.ones((count,3)),
                           curvature_flux=jnp.zeros(count), A0plus=jnp.zeros((count,3,3)),
                           bn=bn,
                           wall_foot_to_hit_area_ratio=jnp.ones(2))
    options=RuntimeOptions()
    plan=SimpleNamespace(wall_ops=wall,q=q,params=SimpleNamespace(tau=options.tau,rho_star=.00045),
                         qparams=(options.tau,options.mu),chi=jnp.ones(6),runtime_options=options,
                         ctx=SimpleNamespace(plan=SimpleNamespace(structure=SimpleNamespace(n_eta=E,n=N,deta=.5))))
    plan.endpoint = dict(weight=sg, trace=R, traction=R, traction_weight=jnp.ones(2))
    res=Residual(jnp.zeros((2,3)),jnp.zeros(2),jnp.zeros(2),
                 jnp.zeros(count),jnp.zeros(count),jnp.zeros(count),
                 jnp.zeros((count,3)),jnp.zeros((count,2)),
                 jnp.zeros(2),jnp.zeros(2),jnp.zeros(2),jnp.zeros((2,2)))
    t0=Closure(res,U[:,:3],wall_law='conducting_wall')
    # Cancel the resting floating/Bohm offsets along a prescribed affine
    # residual path while keeping conducting_wall admittance and the thermal rest state fixed.
    floating=.5*np.log(options.mu/(4*np.pi))
    sound=np.sqrt(2.)

    def differences(eps):
        p0=perpendicular_wall_relations(U,plan,t0)
        q0=wall_state(plan,U,jnp.ones(count),t0)[0]
        residual=res._replace(surface_vi=res.surface_vi-(1.-eps)*sound,
                              p_psi=res.p_psi-(1.-eps)*floating,
                              p_velocity=res.p_velocity-(1.-eps)*sound*bn[:,None])
        t1=replace(t0,wall_law='floating_wall',residual=residual)
        p1=perpendicular_wall_relations(U,plan,t1)
        g1=wall_state(plan,U,jnp.ones(count),t1)[0]
        return jnp.stack([jnp.max(jnp.abs(p1[key]-p0[key])) for key in ('psi','flux','velocity')]
                         + [jnp.max(jnp.abs(g1-q0))])

    epsilons=(1., .1, .01, .001, 0.)
    measured=np.asarray(jax.jit(jax.vmap(differences))(jnp.asarray(epsilons)))
    for eps,numbers in zip(epsilons,measured):
        print(f'Conductor residual eps={eps:g}, max differences '
              f'P psi/flux/velocity and Q g {numbers.tolist()}')
    assert np.isfinite(measured).all()
    np.testing.assert_allclose(measured[-1], 0., atol=2e-7)


def test_owner_pcg_honours_maxit(runtime_module):
    import jax.numpy as jnp

    sbp = runtime_module('operators.perp.sbp_owner')
    slabs = sbp.SlabLayout(4, 1)
    size = 12
    A = 2*jnp.eye(size) - jnp.eye(size, k=1) - jnp.eye(size, k=-1)

    def matvec(x):
        return (A @ x.reshape(-1)).reshape(x.shape)

    def norm(r):
        return jnp.sqrt(jnp.sum(r*r))

    rhs = jnp.ones((4, 3))
    _, info = sbp._solve(matvec, rhs, lambda r: r, norm, 1e-14, slabs, 2)
    assert int(info['iterations']) == 2 and not bool(info['converged'])
    x, info = sbp._solve(matvec, rhs, lambda r: r, norm, 1e-5, slabs, 50)
    assert bool(info['converged']) and int(info['iterations']) <= size
    assert float(norm(matvec(x) - rhs)) <= 1e-5*float(norm(rhs))


def test_afc_action_has_a_jvp(runtime_module):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from scipy import sparse

    afc = runtime_module('drb.afc')
    LocalLayout = runtime_module('operators.parallel.owner_products').LocalLayout
    mesh = Mesh(np.asarray(jax.devices('cpu')[:1]), ('records',))
    nodes = LocalLayout(4, 4, 1, {0: np.arange(4, dtype=np.int32)})
    # Symmetric stiffness with zero row sums and one wrong-sign pair (0, 2).
    K = np.array([[1., -2., 1., 0.], [-2., 3., -1., 0.], [1., -1., 1., -1.], [0., 0., -1., 1.]])
    edges = (np.array([0]), np.array([0]), np.array([2]), np.array([1.]))
    diag = K.diagonal() + np.array([1., 0., 1., 0.])
    graph = afc.build_owner_limiter_graph(mesh, nodes, {0: sparse.csr_matrix(K)}, {0: edges}, {0: diag})
    mass, chi = nodes.put({0: np.ones(4)}, mesh), jnp.ones(3)
    u = nodes.put({0: np.array([[1., 2., 1.], [2., 1., 3.], [1.5, 1.5, 1.2], [1., 2.5, 2.]])}, mesh)
    du = nodes.put({0: np.linspace(-1., 1., 12).reshape(4, 3)}, mesh)

    def f(x):
        return afc.owner_action(graph, x, chi, mass)[0]

    _, tangent = jax.jvp(f, (u,), (du,))
    eps = 1e-3
    fd = (f(u + eps*du) - f(u - eps*du)) / (2*eps)
    np.testing.assert_allclose(np.asarray(tangent), np.asarray(fd), rtol=1e-2, atol=1e-2)


def test_shifted_plane_factors_invert_the_shifted_plane_blocks(runtime_module):
    import numpy as np
    import scipy.sparse as sp

    sbp = runtime_module('operators.perp.sbp_owner')
    pc = runtime_module('operators.perp.plane_preconditioner')
    rng = np.random.default_rng(0)
    P, planes = 8, 2
    dense = []
    for _ in range(planes):
        B = rng.standard_normal((P, P))
        dense.append(B @ B.T + np.eye(P))
    blocks = [(k, k + 1, sp.csr_matrix(M)) for k, M in enumerate(dense)]
    diagonal = rng.uniform(1., 50., (planes, P))
    factors = pc.build_core_schur_preconditioner(sbp.shift_blocks(blocks, diagonal), n_planes=planes, n_core=2,
                                                 n_rings=2, ring_size=3, rings_per_block=1, factor_dtype='float64')
    r = rng.standard_normal((planes, P))
    expected = np.stack([np.linalg.solve(M + np.diag(d), x) for M, d, x in zip(dense, diagonal, r)])
    np.testing.assert_allclose(np.asarray(pc.apply_core_schur_preconditioner(factors, r.reshape(-1))).reshape(r.shape),
                               expected, rtol=1e-10)


def test_owner_pcg_reuses_only_better_guesses_and_differentiates_the_equation(runtime_module):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from tests.fci_nodal.support.backend import enable_x64

    sbp = runtime_module('operators.perp.sbp_owner')
    slabs = sbp.SlabLayout(4, 1)

    with enable_x64():
        diagonal = jnp.arange(1., 9.).reshape(4, 2)
        rhs = diagonal * 3.
        exact = rhs / diagonal

        def solve(b, guess, maxit=16):
            return sbp._solve(lambda x: diagonal*x, b, lambda r: r, jnp.linalg.norm,
                              1e-12, slabs, maxit, initial=guess)

        for b, guess in [(rhs, exact), (jnp.zeros_like(rhs), exact)]:
            x, status = solve(b, guess)
            assert int(status['iterations']) == 0 and bool(status['converged'])
            np.testing.assert_array_equal(diagonal*x, b)

        # The stopping threshold is relative to b, even for tiny corrections.
        _, status = solve(rhs, exact * (1. + 1e-14))
        assert 0 < float(status['relative_residual']) < 1e-12 and int(status['iterations']) == 0
        # With no iterations the returned vector exposes the selected start.
        x, status = solve(rhs, -100.*exact, maxit=0)
        np.testing.assert_array_equal(x, jnp.zeros_like(rhs))
        assert float(status['relative_residual']) == 1. and not bool(status['converged'])

        def f(b, guess):
            return solve(b, guess)[0]

        tangent = jnp.ones_like(rhs) * 1e-12
        _, jvp = jax.jvp(f, (rhs, exact), (tangent, exact))
        vjp, seed_grad = jax.vjp(f, rhs, exact)[1](tangent)
        for derivative in (jvp, vjp):
            np.testing.assert_allclose(derivative, tangent / diagonal, rtol=1e-11)
        np.testing.assert_array_equal(seed_grad, jnp.zeros_like(rhs))


def test_polarization_reprojects_guess_with_current_wall_and_source(runtime_module, monkeypatch):
    import jax.numpy as jnp
    import numpy as np
    from tests.fci_nodal.support.backend import enable_x64

    sbp = runtime_module('operators.perp.sbp_owner')
    monkeypatch.setattr(sbp, 'precondition_owner', lambda factors, r, slabs: r)
    with enable_x64():
        slabs = sbp.SlabLayout(4, 1)
        matrix = jnp.array([[2., -1.], [-1., 3.]])
        omega = jnp.ones((4, 2))
        source = jnp.full_like(omega, 2.)
        datum = jnp.arange(4.)
        expected = jnp.column_stack(((1. + datum) / 2., datum))
        previous = expected.at[:, 1].set(-10.)
        psi, status = sbp.strong_psi_owner(
            omega, jnp.ones_like(omega), datum, source, None, slabs,
            rho_star=1., rtol=1e-12, maxit=4, positive=lambda x: x @ matrix,
            project=lambda x: x.at[:, 1].set(0.),
            lift=lambda d: jnp.column_stack((jnp.zeros_like(d), d)), initial=previous)
        assert int(status['iterations']) == 0 and bool(status['converged'])
        np.testing.assert_array_equal(psi, expected)
