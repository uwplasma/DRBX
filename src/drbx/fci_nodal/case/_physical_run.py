"""Physical initial-value run: a seeded blob on a uniform background through the owner step."""

from math import ceil
from time import perf_counter

from functools import cache

from ._mms_stages import _gpus, _local, _solver_scalars, _with_root_recovery, _write_rows
from ._receipts import write_json
from ..options import CONDUCTING_WALL


def blob(coords, physical):
    """Six-field state: background (n, Te, Ti) plus amplitude*exp(-r^2/width^2), zero flows and vorticity.

    coords holds the logical radius u and poloidal angle theta of each node, and r is
    the distance to center = (u0, theta0) on the logical disk x = u cos theta, y = u sin theta.
    The seed is uniform in eta, so it is a filament along the toroidal planes, not along B.
    """
    import jax.numpy as jnp

    (u0, t0), u, theta = physical["center"], coords[:, 0], coords[:, 1]
    r2 = (u*jnp.cos(theta) - u0*jnp.cos(t0))**2 + (u*jnp.sin(theta) - u0*jnp.sin(t0))**2
    z = jnp.asarray(physical["background"]) + jnp.asarray(physical["amplitude"])*jnp.exp(-r2/physical["width"]**2)[:, None]
    return jnp.concatenate((z, jnp.zeros_like(z)), axis=1)


def setup(options, inputs):
    """Load the case and return (resolution, force, raw, update, stage, initial state)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from .storage import CaseReader
    from ..drb import Switches
    from ..drb.operator import WallData
    from ..drb.owner_load import case_layout, load_case_resolution
    from ..drb.owner_operator import owner_actions
    from ..drb.walls import make_wall_data
    from ..mms.evolved import Stage

    runtime, physical = options["runtime"], options["physical"]
    law, background = physical["wall_law"], tuple(physical["background"])
    if law == CONDUCTING_WALL and ((runtime.tau, runtime.mu) != (1., 1836.) or background != (1., 1., 1.)):
        # drb/wall_traction.py and walls.parallel_wall_relations linearize this law about that state.
        raise ValueError("conducting_wall needs tau = 1, mu = 1836 and background = [1, 1, 1]")
    devices = _gpus(jax, runtime.owner_count) if options.get("device") == "gpu" else None
    with CaseReader(inputs["case"]) as reader:
        expected = inputs.get("case_id")
        if expected is not None and expected != reader.case_id:
            raise ValueError("The selected case changed before the physical run")
        layout = case_layout(reader.metadata)
        resolution = load_case_resolution(reader, runtime, devices=devices, ampere_preconditioner="shifted", wall_law=law)
    switches = Switches(em="on", wall=law)
    raw, force, update = owner_actions(resolution, switches=switches, optimistic_recovery=True)

    @cache
    def full_actions():
        return owner_actions(resolution, switches=switches)

    raw = _with_root_recovery(raw, lambda *args, **kwargs: full_actions()[0](*args, **kwargs))
    force = _with_root_recovery(force, lambda *args, **kwargs: full_actions()[1](*args, **kwargs))
    plan, nodes = resolution.plan, resolution.q.nodes
    # No sources and constant wall data: the exterior state of the perpendicular wall flux is the background.
    z_ext = jnp.broadcast_to(jnp.asarray(background), (len(plan.wall_ops.Js), 3))
    wall_data = make_wall_data(plan, WallData(), wall_law=law, z_ext=z_ext)
    stage = Stage(None, 0., 0., wall_data)
    coords = nodes.put({owner: np.stack((layout.node_u[ids % layout.P], layout.node_theta[ids % layout.P]), -1)
                        for owner, ids in nodes.ids_by_owner.items()}, resolution.q.mesh)
    neutral = jnp.asarray([*background, 0., 0., 0.])
    u = jax.jit(lambda c, active: jnp.where(active[:, None], blob(c, physical), neutral))(coords, resolution.node_active)
    from ..drb.walls import compatible_state
    return resolution, force, raw, update, stage, compatible_state(u, plan, stage.wall)


def _bound_record(bound, plan):
    """Represent an unbounded step for disabled diffusion as JSON null."""
    import numpy as np

    result = {k: np.asarray(_local(v)).tolist() for k, v in bound.items()}
    for name, start in (("bounds_n_Te_Ti", 0), ("bounds_Vi_Ve", 3)):
        if name in result:
            for i, value in enumerate(result[name]):
                if np.isposinf(value) and plan.chi[start + i] == 0:
                    result[name][i] = None
    return result


def run(options, out, inputs):
    """Advance the seeded state; write the final owner state and result.json to out."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ..drb.owner_operator import owner_step, owner_timestep

    physical = options["physical"]
    resolution, force, _, update, stage, u = setup(options, inputs)
    bound, dt = owner_timestep(resolution)
    dt = float(_local(dt))
    if not np.isfinite(dt) or dt <= 0:
        raise ArithmeticError("The owner time step must be finite and positive")
    steps, end = physical["steps"], physical.get("end_time")
    if end is not None:
        steps = ceil(end/dt - 1e-12)

    def rhs(u, m):
        result, aux = jax.block_until_ready(force(u, m))
        return result, _solver_scalars(aux)


    def observe(valid):
        if not bool(_local(valid)):
            raise ArithmeticError("Nonfinite or nonpositive owner state")

    H = resolution.plan.wall_ops.H
    content = jax.jit(lambda u: jnp.sum(jnp.where(resolution.node_active, H*u[:, 0], 0.)))
    t, seconds, particles, solves = 0., [], [float(_local(content(u)))], []
    for step in range(steps):
        h = end - t if end is not None and step == steps - 1 else dt
        begin = perf_counter()
        u, info, _ = owner_step(rhs, u, t, h, prepare=lambda _: stage, update=update, observe=observe, m0=stage)
        seconds.append(perf_counter() - begin)
        t += h
        particles.append(float(_local(content(u))))
        solves.append(info)
    (out/"owners").mkdir(exist_ok=True)
    _write_rows(out/"owners", resolution, dict(U=u), name="state")
    summary = out/"result.json"
    write_json(summary, dict(time=t, steps=steps, dt=dt, step_seconds=seconds, particles=particles, solves=solves,
                             positivity_bound=_bound_record(bound, resolution.plan)))
    return {"owner_state": out/"owners", "summary": summary}, 0
