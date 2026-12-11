"""Dirichlet parallel diffusion rows next to a wall leg, on one field line with the build's mass and stiffness."""
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from drbx.fci_nodal.drb import afc
from drbx.fci_nodal.drb.owner_operator import owner_timestep


def line(ell, h=.1, n=6, mu=2.):
    """Nodes x_j = j*h; faces between neighbours; one wall leg of length ell after the last node.

    Same arithmetic as the build: H = H0 + mu*ell (wall credit), MB_V = ell*(mu+As)/4 with As = mu,
    K_D = K + KB with KB = mu/ell on the foot, load_D = mu/ell*g. Returns load_D - K_D x^2, K_D,
    the Vi/Ve row mass H - MB_V and the slab mass Hp = mu*h.
    """
    K = np.zeros((n, n))
    H = np.zeros(n)
    for j in range(n-1):
        d = np.zeros(n); d[j], d[j+1] = -1/h, 1/h
        K += mu*h*np.outer(d, d)
        H[j:j+2] += mu*h/2
    H[0] += mu*h/2
    K[0, 0] += mu/h                     # node 0: a full-length leg to a wall at x = -h
    H[-1] += mu*ell
    MB = np.zeros(n); MB[-1] = ell*mu/2
    K[-1, -1] += mu/ell
    x = h*np.arange(n)
    walls = np.zeros(n); walls[0], walls[-1] = mu/h*(-h)**2, mu/ell*(x[-1]+ell)**2
    return walls - K @ x**2, K, H - MB, np.full(n, mu*h)


@pytest.mark.parametrize("ell", [.1, .05, .02, 1e-3])
def test_wall_row_is_consistent_for_quadratics(ell):
    """d2(x^2)/ds2 = 2 in every row: the row is the three-point difference over -h, 0, ell (Hill et al. 2017)."""
    numerator, _, mass, Hp = line(ell)
    np.testing.assert_allclose(numerator / mass, 2., rtol=1e-12)
    assert (numerator / Hp)[-1] == pytest.approx((.1+ell)/.1)


def ssprk3_growth(K, mass, dt, steps=200):
    """Ratio of the mass-weighted norm after and before SSPRK3 steps of m dV/dt = -K V."""
    v0 = np.random.default_rng(0).standard_normal(len(mass))
    v = v0
    def f(u):
        return -(K @ u)/mass
    for _ in range(steps):
        a = v + dt*f(v)
        b = .75*v + .25*(a + dt*f(a))
        v = v/3 + 2/3*(b + dt*f(b))
    return np.sqrt(v @ (mass*v) / (v0 @ (mass*v0)))


def test_short_wall_leg_sets_a_stable_vi_ve_step(monkeypatch):
    """A leg of h/100 limits the step; SSPRK3 is stable at the rule step and grows at 1.5 times it."""
    _, K, mass, Hp = line(1e-3, n=40)
    chi = jnp.array([1., 1., 1., 2., 3., 1.])
    monkeypatch.setattr(afc, "owner_positivity_bound", lambda graph, m, c: dict(
        bounds_n_Te_Ti=jnp.full(3, 1e3), low_diagonal_over_Hp_max=jnp.asarray(0.), minimum=jnp.asarray(1e3)))
    q = dict(dirichlet_row_abs_sum=jnp.asarray(np.abs(K).sum(1)), dirichlet_mass=jnp.asarray(mass))
    bound, dt = owner_timestep(SimpleNamespace(plan=SimpleNamespace(
        afc=None, electron_afc=None, chi=chi, wall_ops=SimpleNamespace(H=jnp.asarray(Hp)), q=q)))
    rate = np.max(np.abs(K).sum(1)/mass)
    np.testing.assert_allclose(bound["bounds_Vi_Ve"], [2/(2*rate), 2/(3*rate)], rtol=1e-12)
    np.testing.assert_allclose(dt, .9*2/(3*rate), rtol=1e-12)
    lam = np.max(np.linalg.eigvalsh(K/np.sqrt(np.outer(mass, mass))))
    assert .9 < lam/rate <= 1.
    stiff = 3*K
    assert ssprk3_growth(stiff, mass, float(dt)) <= 1.
    assert ssprk3_growth(stiff, mass, 1.5*float(dt)) > 1e3
