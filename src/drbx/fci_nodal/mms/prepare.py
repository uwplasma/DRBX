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


def prepare_case_rows(resolution, reference, *, wall_law, field_profile, chi, diffusion, log=print):
    import jax
    from types import SimpleNamespace
    from .cache import place_mms_rows
    from .manufactured_field_data import _manufactured_field_rows
    from ..drb.owner_route_store import addressable

    local = addressable(resolution.q.mesh)
    cpu = jax.local_devices(backend="cpu")[0]
    with jax.default_device(cpu):
        log("MMS replaying the case tracing checkpoint on CPU", flush=True)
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
        launches[owner] = wall[:,0].astype(np.int64)
        log(f"MMS owner {owner}: sampling reference geometry on CPU", flush=True)
        with jax.default_device(cpu):
            ref = SimpleNamespace(**perp.read(owner,leaves=leaves))
            geometry = _parallel_geometry(evaluator,ref.points.reshape(-1,3),hit)
        log(f"MMS owner {owner}: preparing fields on {device.platform}", flush=True)
        with jax.default_device(device):
            data = _manufactured_field_rows(ref,hit,geometry,-geometry["along_logmag"],
                jax.device_put(coeff,device),modes,jax.device_put(chi,device),jax.device_put(diffusion,device),
                wall_law=wall_law,field_profile=field_profile,c_j=C_J)
            rows[owner] = dict(data,wall_ginv=data["wall_ginv"].reshape(-1,3))
    return place_mms_rows(resolution,rows), launches
