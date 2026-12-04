"""Physical initial-value run: a seeded blob on a uniform background through the owner step."""

from math import ceil
from pathlib import Path
from time import perf_counter

from ._owner_inputs import OwnerParallelInputs, validate_inputs
from ._mms_stages import _first_gpu, _local, _solver_scalars, _with_root_recovery, _write_rows
from ._receipts import read_json, write_json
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
    """Load the owner operator and return (resolution, force, raw, project, stage, initial state)."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ..operator_build.perp.sbp_setup import _layout
    from ..drb import Switches
    from ..drb.operator import WallData
    from ..drb.owner_load import load_owner_resolution
    from ..drb.owner_operator import owner_actions
    from ..drb.walls import make_wall_data
    from ..mms.evolved import Stage

    runtime, physical = options["runtime"], options["physical"]
    if physical["wall_law"] == CONDUCTING_WALL and ((runtime.tau, runtime.mu) != (1., 1836.)
                                                   or tuple(physical["background"]) != (1., 1., 1.)):
        # drb/wall_traction.py and walls.parallel_wall_relations linearize this law about that state.
        raise ValueError("conducting_wall needs tau = 1, mu = 1836 and background = [1, 1, 1]")
    gpu = options.get("device") == "gpu"
    p, meta, construction, indexed = validate_inputs(inputs, parts=runtime.owner_count)
    layout = _layout(dict(p.manifest, n=p.manifest["N"]))
    q = OwnerParallelInputs(inputs["owner_parallel_construction"], meta, construction, p)
    wall = inputs["wall_data"]
    if tuple(read_json(wall/"manifest.json")["edges"]) != p.edges:
        raise ValueError("Wall and P owner edges differ")
    with np.load(wall/"constants.npz", allow_pickle=False) as z:
        constants = {name: z[name] for name in ("Om", "Bdiv", "Wm", "gi")}
    resolution = load_owner_resolution(
        layout=layout, owner_p=p, q_products=inputs["owner_parallel"], wall_cache=wall,
        wall_constants=constants, perpendicular_identity_sha256=p.manifest["source_identity_sha256"],
        indexed_geometry=indexed, read_parallel_mass=q.mass, read_parallel_face_stiffness=q.K,
        options=runtime, devices=(_first_gpu(jax),) if gpu else None)
    law = physical["wall_law"]
    switches = Switches(em="on", wall=law, limiter="afc")
    raw, force, project = owner_actions(resolution, switches=switches, optimistic_recovery=gpu)
    if gpu:
        full = owner_actions(resolution, switches=switches)
        raw, force = (_with_root_recovery(f, g) for f, g in zip((raw, force), full))
    plan, nodes = resolution.plan, resolution.q.nodes
    # No sources and constant wall data: the exterior state of the perpendicular wall flux is the background.
    z_ext = jnp.broadcast_to(jnp.asarray(physical["background"]), (len(plan.wall_ops.Js), 3))
    wall_data = make_wall_data(plan, WallData(None, None, None, None, None), wall_law=law, z_ext=z_ext)
    stage = Stage(None, 0., 0., wall_data)
    coords = nodes.put({owner: np.stack((layout.node_u[ids % layout.P], layout.node_theta[ids % layout.P]), -1)
                        for owner, ids in nodes.ids_by_owner.items()}, resolution.q.mesh)
    neutral = jnp.asarray([*physical["background"], 0., 0., 0.])
    u = jax.jit(lambda c, active: jnp.where(active[:, None], blob(c, physical), neutral))(coords, resolution.node_active)
    return resolution, force, raw, project, stage, project(u, stage)


def save_step(folder, resolution, u, *, step, time):
    """Publish one history entry: per-owner node ids and state, then step.json, then an atomic rename."""
    pending = folder.with_name("." + folder.name)
    pending.mkdir(parents=True)
    _write_rows(pending, resolution, dict(U=u), name="state")
    write_json(pending/"step.json", dict(step=step, time=time))
    pending.replace(folder)


def load_step(folder, resolution, neutral):
    """Return the saved state on the owner layout with its time and step."""
    import numpy as np

    nodes, rows = resolution.q.nodes, {}
    for owner, ids in nodes.ids_by_owner.items():
        if not np.array_equal(np.load(folder/f"owner{owner:04d}"/"node_ids.npy"), ids[ids >= 0]):
            raise ValueError(f"{folder} was saved with a different owner layout")
        rows[owner] = np.load(folder/f"owner{owner:04d}"/"nodal_state.npy")
    saved = read_json(folder/"step.json")
    return nodes.put(rows, resolution.q.mesh, np.asarray(neutral)), saved["time"], saved["step"]


def run(options, out, inputs):
    """Advance the seeded state; write the final owner state and result.json to out."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ..drb.owner_operator import owner_step, owner_timestep

    physical = options["physical"]
    resolution, force, _, project, stage, u = setup(options, inputs)
    bound, dt = owner_timestep(resolution)
    dt = float(_local(dt))
    steps, end = physical["steps"], physical.get("end_time")
    if end is not None:
        steps = ceil(end/dt - 1e-12)

    def rhs(u, m):
        result, aux = jax.block_until_ready(force(u, m))
        return result, _solver_scalars(aux)

    check = jax.jit(lambda u: jnp.all(jnp.isfinite(u)) & jnp.all(u[:, :3] > 0))

    def observe(u):
        if not bool(_local(check(u))):
            raise ArithmeticError("Nonfinite or nonpositive owner state")

    H = resolution.plan.wall_ops.H
    content = jax.jit(lambda u: jnp.sum(jnp.where(resolution.node_active, H*u[:, 0], 0.)))
    t, start, every = 0., 0, physical.get("history_every")
    if physical.get("restart") is not None:
        u, t, start = load_step(Path(physical["restart"]), resolution, [*physical["background"], 0., 0., 0.])
    seconds, particles, solves = [], [float(_local(content(u)))], []
    for step in range(start, steps):
        h = end - t if end is not None and step == steps - 1 else dt
        begin = perf_counter()
        u, info, _ = owner_step(rhs, u, t, h, prepare=lambda _: stage, project=project, observe=observe, m0=stage)
        seconds.append(perf_counter() - begin)
        t += h
        particles.append(float(_local(content(u))))
        solves.append(info)
        if every and (step + 1) % every == 0:
            save_step(out/"history"/f"step-{step + 1:08d}", resolution, u, step=step + 1, time=t)
    (out/"owners").mkdir()
    _write_rows(out/"owners", resolution, dict(U=u), name="state")
    summary = out/"result.json"
    write_json(summary, dict(time=t, steps=steps, dt=dt, step_seconds=seconds, particles=particles, solves=solves,
                             positivity_bound={k: np.asarray(_local(v)).tolist() for k, v in bound.items()}))
    return {"owner_state": out/"owners", "summary": summary}, 0
