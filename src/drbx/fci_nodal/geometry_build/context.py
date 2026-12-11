"""Bind cubic geometry kernels to one build's field and nodal layout."""
from functools import partial

import numpy as np

from .dual_cells import build as build_cells


def layout_context(n):
    from ..operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout

    layout = build_zernike_core_ring_layout(n, n_eta=n)
    tau = 2 * np.pi
    return dict(N=n, P=layout.P, NN=n * layout.P, HOP=tau / n,
                build=partial(build_cells, n))
