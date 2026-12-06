"""Dirichlet parallel diffusion rows next to a wall leg, on one field line with the build's mass and stiffness."""
import numpy as np
import pytest

from drbx.fci_nodal.operators.parallel.owner_runtime import CUT_CELL_MASS_FLOOR, dirichlet_row_scale


def line(ell, h=.1, n=6, mu=2.):
    """Nodes x_j = j*h; faces between neighbours; one wall leg of length ell after the last node.

    Same arithmetic as the build: H = H0 + mu*ell (wall credit), MB_V = ell*(mu+As)/4 with As = mu,
    LD = -(H-MB_V)^-1 (K+KB) with KB = mu/ell on the foot, load_D = mu/ell*g/(H-MB_V); Hp is the slab mass mu*h.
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
    KB = np.zeros((n, n)); KB[-1, -1] = mu/ell
    LD = -np.diag(1/(H-MB))@(K+KB)
    x = h*np.arange(n)
    walls = np.zeros(n); walls[0], walls[-1] = mu/h*(-h)**2, mu/ell*(x[-1]+ell)**2
    load = walls/(H-MB)
    Hp = np.full(n, mu*h)
    return LD@x**2+load, (H-MB)/H, H/Hp


@pytest.mark.parametrize("ell", [.1, .05, .02])
def test_wall_row_is_consistent_for_quadratics(ell):
    """d2(x^2)/ds2 = 2 in every row: the row is the three-point difference over -h, 0, ell (Hill et al. 2017)."""
    rate, dmc, ratio = line(ell, h=.1)
    scaled = rate*np.asarray(dirichlet_row_scale(dmc, ratio))
    np.testing.assert_allclose(scaled, 2., rtol=1e-12)
    old = rate*dmc*ratio                # the former per-Hp row: 2*(h+ell)/(2h) at the cut row
    assert old[-1] == pytest.approx((.1+ell)/.1)


def test_short_leg_rate_is_bounded():
    """A node whose field line hits the wall on both sides within ell1+ell2 < h gets the floored mass."""
    h, ell1, ell2 = .1, 1e-3, 2e-3
    H, MB, Hp = ell1+ell2, (ell1+ell2)/2, h                     # per unit area: wall credit only, no faces
    dmc, ratio = np.array([(H-MB)/H]), np.array([H/Hp])
    scale = np.asarray(dirichlet_row_scale(dmc, ratio))
    np.testing.assert_allclose(scale*(1/(H-MB)), 1/(CUT_CELL_MASS_FLOOR*Hp), rtol=1e-12)
    # rate relative to the former per-Hp row is bounded by 1/floor
    np.testing.assert_allclose(scale/(dmc*ratio), 1/CUT_CELL_MASS_FLOOR, rtol=1e-12)
