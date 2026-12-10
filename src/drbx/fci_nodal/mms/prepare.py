"""Prepare the manufactured field with explicitly supplied perpendicular and parallel inputs."""
import numpy as np

from .manufactured_field_data import flow_inputs, C_J


def _parallel_geometry(evaluator, nodes, hits):
    from ..evaluators.magnetic_derivatives import FD_STEPS, magnetic_derivatives

    magnetic = magnetic_derivatives(evaluator,nodes,FD_STEPS[-1])
    b = magnetic["b"]
    along = magnetic["along_logmag"]
    hit_b = np.empty((0,3))
    if len(hits):
        field,magnitude,_,_ = evaluator(hits)
        hit_b = field / magnitude[:,None]
    return dict(b=b,c=magnetic["along_db"]-along[:,None]*b,along_logmag=along,hit_b=hit_b)


def prepare_case_rows(resolution, reference, *, wall_law, field_profile, chi, diffusion):
    import jax
    from types import SimpleNamespace
    from .cache import place_mms_rows
    from .manufactured_field_data import _manufactured_field_rows, base_jets
    from ..operator_build.parallel.endpoint import quadrature_points
    from ..options import FLOATING_WALL
    from ..drb.owner_route_store import addressable

    local = addressable(resolution.q.mesh)
    evaluator, flow, perp, read_hits = reference(tuple(owner for owner,_ in local))
    coeff, modes = flow_inputs(flow)
    leaves = ("points","wall_points","h","jac","K","B","A","divA","wall_A_row","wall_J","wall_ginv_u")
    rows, launches = {}, {}
    for owner, device in local:
        ids, wall = read_hits(owner)
        expected = resolution.q.walls.ids_by_owner[owner]
        if not np.array_equal(ids,expected[expected>=0]):
            raise ValueError("Manufactured hit ordinals differ from case")
        hit = wall[:,1:4]
        ref = SimpleNamespace(**perp.read(owner,leaves=leaves))
        launches[owner] = wall[:,0].astype(np.int64)
        with jax.default_device(device):
            geometry = _parallel_geometry(evaluator,ref.points.reshape(-1,3),hit)
            data = _manufactured_field_rows(ref,hit,geometry,-geometry["along_logmag"],
                jax.device_put(coeff,device),modes,jax.device_put(chi,device),jax.device_put(diffusion,device),
                wall_law=wall_law,field_profile=field_profile,c_j=C_J)
            lo,hi = resolution.slabs.edges[owner:owner+2]
            sites = quadrature_points(perp.layout,slice(lo,hi))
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
