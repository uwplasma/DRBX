"""SBP curvature derivative on the nodal SBP layout: the split-form derivative along the curvature flux.

Continuum form, fields ``(n, Te, Ti, omega, phi)``::

    rhs[0:4] = M_psi(q) C(q)[0:4] + coeff C(psi),   coeff = (-2 n, -4 Te / 3, -4 Ti / 3, 0),   C(f) = (K / B) . grad f,

with ``M_psi = curvature_principal_matrix(n, Te, Ti, B, tau, psi=psi)`` and ``C(psi) = C(phi) + tau C(Ti)``
(``"phi_plus_tau_ti"``) or ``C(phi) + tau (Ti C(n) + n C(Ti))`` (``"phi_plus_tau_pi"``). The owner operator applies
``M_psi`` and the wall correction in ``drb/walls.py``.

Discretisation. ``F = |J| K / B`` (``curvature_flux``) is divergence free in the continuum (``|J| K / B = curl(b_cov / B) / 2``)
and plays the role of the bracket's E x B flux. The scalar derivative along it is the split form of the bracket::

    C_h g = -(T_F g + c g / 2) -> + (F / |J|) . grad g,       c = -2 T_F(1),

with ``T_F`` the transport of ``sbp_bracket`` (centred interface SAT and wall product correction included), so
``C_h(1) = 0`` and ``sum_H [f C_h g + g C_h f] = sum_walls Omega sigma v a_f a_g - sum_H c f g`` exactly (``v`` the normal trace
of ``F``, ``a`` the wall traces).

Array conventions are those of ``sbp_ops``: ``F (E, P, 3)``, ``q (E, P, 5)``; functions ending in ``_ext`` take
halo-extended ``F`` and fields (halo >= 3) and return the owned planes.
"""
from __future__ import annotations

import jax.numpy as jnp

from .curvature_principal import curvature_principal_matrix
from .sbp_bracket import compressibility_ext, transport_ext
from .sbp_ops import bc, crop, halo_of
from ..nodal.nodal_plan import NodalPlan

PSI_VARIANTS = ("phi_plus_tau_ti", "phi_plus_tau_pi")

__all__ = ["PSI_VARIANTS", "curvature_flux", "curvature_derivative_ext"]


def curvature_flux(plan: NodalPlan):
    """``F = |J| K / B`` in each block's frame, ``(E, P, 3)`` (divergence free in the continuum)."""
    return plan.jac[..., None] * plan.K / plan.B[..., None]


def curvature_derivative_ext(plan: NodalPlan, F_ext, g_ext, c=None):
    """``C_h g = -(T_F g + c g / 2)`` on the owned planes; ``g (E, P[, ...])`` carries any trailing field axes."""
    h = halo_of(plan, g_ext)
    if c is None:
        c = compressibility_ext(plan, F_ext)
    T = transport_ext(plan, F_ext, g_ext)
    return -(T + 0.5 * bc(c, T) * crop(g_ext, h))


def _material(n, te, ti, b, tau, psi, x):
    """``M_psi(n, Te, Ti, B) x`` for ``x (..., 4)`` (the matrix is not assembled for the caller)."""
    M = curvature_principal_matrix(n, te, ti, b, tau, psi=psi)
    return jnp.einsum("...ij,...j->...i", M, x)
