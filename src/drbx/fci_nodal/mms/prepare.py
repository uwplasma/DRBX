"""Prepare the manufactured field with explicitly supplied perpendicular and parallel inputs."""
import numpy as np

from ..evaluators.magnetic_field import unit_field_divergence
from .manufactured_field_data import flow_inputs, C_J


def _parallel_geometry(evaluator, nodes, hits):
    # Keep the full metric derivative tensors local to each batch.
    b = np.empty((len(nodes), 3))
    c = np.empty_like(b)
    divb = np.empty(len(nodes))
    for first in range(0, len(nodes), 2048):
        block = slice(first, first + 2048)
        magnetic = evaluator.derivatives(nodes[block])
        b[block] = magnetic["b"]
        divb[block] = unit_field_divergence(magnetic)
        # c multiplies grad f after expanding div(b (b.grad f)) in logical coordinates.
        c[block] = magnetic["along_db"] + divb[block, None] * b[block]
    hit_b = np.empty((0, 3))
    if len(hits):
        field, magnitude, _, _ = evaluator(hits)
        hit_b = field / magnitude[:, None]
    return dict(b=b, c=c, divb=divb, hit_b=hit_b)


def prepare_case_rows(resolution, case, reference, *, wall_law, field_profile, chi, diffusion):
    import jax
    from types import SimpleNamespace
    from .cache import place_mms_rows
    from .manufactured_field_data import _manufactured_field_rows, base_jets
    from ..operator_build.parallel.endpoint import quadrature_points
    from ..options import FLOATING_WALL
    from ..drb.owner_route_store import addressable
    from ..case.reference import wall_geometry

    local = addressable(resolution.q.mesh)
    evaluator, flow, layout, slab = reference(case)
    coeff, modes = flow_inputs(flow)
    rows, launches = {}, {}
    for owner, device in local:
        hit, launches[owner] = wall_geometry(case, owner)
        lo, hi = resolution.slabs.edges[owner:owner+2]
        ref = SimpleNamespace(**slab(lo, hi))
        with jax.default_device(device):
            geometry = _parallel_geometry(evaluator,ref.points.reshape(-1,3),hit)
            data = _manufactured_field_rows(ref,hit,geometry,
                jax.device_put(coeff,device),modes,jax.device_put(chi,device),jax.device_put(diffusion,device),
                wall_law=wall_law,field_profile=field_profile,c_j=C_J)
            sites = quadrature_points(layout,slice(lo,hi))
            surface = []
            for begin in range(0,len(sites),2048):
                pts = sites[begin:begin+2048]
                B,mag,_,_ = evaluator(pts)
                jets,_ = base_jets(pts,coeff,.5 if wall_law==FLOATING_WALL else 0.,C_J,
                                   modes=modes,field_profile=field_profile,wall_law=wall_law)
                ds = np.einsum('pi,pfi->pf',B/mag[:,None],np.asarray(jets.gradient[:,:5]))
                surface.append(np.column_stack((jets.value[:,:6],ds)))
            data['surface_samples'] = np.concatenate(surface)
            rows[owner] = data
    return place_mms_rows(resolution,rows), launches
