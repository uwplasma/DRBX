"""Bind cubic geometry kernels to one build's field and nodal layout."""
from functools import partial

import numpy as np

from ..evaluators.magnetic_field import Evaluator, _MISSING
from .compiled_cell_locator import locate
from .dual_cells import build as build_cells


def context(config):
    from ..operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout

    files = config['files']
    ev = Evaluator(files.get('metric_cache', _MISSING), files['field_table'],
                   filter_spec=config.get('filter_spec', _MISSING),
                   field_periods=config.get('field_periods', _MISSING), table_first=True)
    ev.capacity = config['config']['geometry_capacity']
    ev._evaluate = ev.fn
    ev.beta_min = float('inf')
    ev.beta_max = -float('inf')
    ev.max_u = 0.
    n = config['N']
    layout = build_zernike_core_ring_layout(n, n_eta=n)
    tau = 2 * np.pi
    return dict(N=n, P=layout.P, NN=n * layout.P, HOP=tau / n,
                build=partial(build_cells, n), locate=locate), ev
