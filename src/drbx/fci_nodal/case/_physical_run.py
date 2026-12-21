"""Physical initial-value run: a seeded blob on a uniform background through the owner step."""

from math import ceil, isfinite
from sys import float_info
from pathlib import Path
import shutil
from time import perf_counter

from functools import cache

from ._mms_stages import _gpus, _local, _solver_scalars, _with_root_recovery, _write_rows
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


def save_step(folder, resolution, u, *, step, time, wall_law=None, case_id=None):
    """Publish one history entry: per-owner node ids and state, then step.json, then swap into place."""
    pending = folder.with_name("." + folder.name)
    old = folder.with_name("." + folder.name + ".old")
    if old.exists() and not folder.exists():
        old.rename(folder)
    for stale in (pending, old):
        shutil.rmtree(stale, ignore_errors=True)
    pending.mkdir(parents=True)
    try:
        _write_rows(pending, resolution, dict(U=u), name="state")
        write_json(pending/"step.json", dict(step=step, time=time, wall_law=wall_law, case_id=case_id))
    except BaseException:
        shutil.rmtree(pending, ignore_errors=True)
        raise
    if not folder.exists():
        pending.rename(folder)
        return
    folder.rename(old)
    try:
        pending.rename(folder)
    except BaseException:
        old.rename(folder)
        shutil.rmtree(pending, ignore_errors=True)
        raise
    shutil.rmtree(old, ignore_errors=True)


def load_step(folder, resolution, neutral, *, wall_law=None, project=None, case_id=None):
    """Return the saved state on the owner layout with its time and step."""
    import numpy as np

    saved = read_json(folder/"step.json")
    time, step = (saved.get("time"), saved.get("step")) if isinstance(saved, dict) else (None, None)
    # The bounds reject NaN, infinities and integers beyond the float range.
    if type(time) not in (int, float) or not 0 <= time <= float_info.max or type(step) is not int or step < 0:
        raise ValueError(f"{folder/'step.json'} needs a finite time >= 0 and an integer step >= 0, "
                         f"not time={time!r} and step={step!r}")
    if case_id is not None and saved.get("case_id") != case_id:
        raise ValueError(f"{folder} was saved for case {saved.get('case_id')!r}, not {case_id!r}")
    nodes, rows = resolution.q.nodes, {}
    for owner, ids in nodes.ids_by_owner.items():
        active = ids[ids >= 0]
        if not np.array_equal(np.load(folder/f"owner{owner:04d}"/"node_ids.npy"), active):
            raise ValueError(f"{folder} was saved with a different owner layout")
        state = np.load(folder/f"owner{owner:04d}"/"nodal_state.npy")
        expected_shape = (len(active), 6)
        if state.shape != expected_shape or not np.issubdtype(state.dtype, np.floating) or not np.all(np.isfinite(state)):
            raise ValueError(f"{folder} owner{owner:04d} state must be finite float with shape {expected_shape}")
        rows[owner] = state
    u = nodes.put(rows, resolution.q.mesh, np.asarray(neutral))
    # Only conducting walls add a strong electron-temperature condition.
    if wall_law == CONDUCTING_WALL and saved.get("wall_law") != wall_law:
        u = project(u)
    return u, time, step


def run(options, out, inputs):
    """Advance the seeded state; write the final owner state and result.json to out."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from ..drb.owner_operator import owner_step, owner_timestep
    from ..drb.walls import compatible_state

    physical = options["physical"]
    resolution, force, _, update, stage, u = setup(options, inputs)
    case_id = inputs.get("case_id")
    if case_id is None and inputs.get("case") is not None:
        from .storage import CaseReader

        with CaseReader(inputs["case"]) as reader:
            case_id = reader.case_id
    bound, dt = owner_timestep(resolution)
    dt = float(_local(dt))
    if not np.isfinite(dt) or dt <= 0:
        raise ArithmeticError("The owner time step must be finite and positive")
    steps, end = physical["steps"], physical.get("end_time")
    if end is not None and not isfinite(end):
        raise ValueError("end_time must be finite")

    def rhs(u, m):
        result, aux = jax.block_until_ready(force(u, m))
        return result, _solver_scalars(aux)


    def observe(valid):
        if not bool(_local(valid)):
            raise ArithmeticError("Nonfinite or nonpositive owner state")

    H = resolution.plan.wall_ops.H
    content = jax.jit(lambda u: jnp.sum(jnp.where(resolution.node_active, H*u[:, 0], 0.)))
    t, start, every = 0., 0, physical.get("history_every")
    if physical.get("restart") is not None:
        u, t, start = load_step(Path(physical["restart"]), resolution, [*physical["background"], 0., 0., 0.],
                                wall_law=physical["wall_law"], project=lambda x: compatible_state(x, resolution.plan, stage.wall),
                                case_id=case_id)
    if (end is None and steps < start) or (end is not None and end < t):
        raise ValueError("Requested endpoint is before the saved step or time")
    start_time, step = t, start
    if end is None:
        count = steps - start
    elif end == start_time:
        count = 0
    else:
        ratio = (end - start_time) / dt
        if not isfinite(ratio):
            raise ArithmeticError("Physical timestep cannot advance time")
        count = max(1, ceil(ratio - 1e-12 * max(1.0, ratio)))
    seconds, particles, solves = [], [float(_local(content(u)))], []
    for k in range(1, count + 1):
        if end is None:
            h, t_next = dt, t + dt
        else:
            t_next = end if k == count else start_time + k * dt
            h = dt if k < count else min(dt, end - t)
        if not isfinite(h) or h <= 0 or t_next <= t:
            raise ArithmeticError("Physical timestep cannot advance time")
        begin = perf_counter()
        u, info, _ = owner_step(rhs, u, t, h, prepare=lambda _: stage, update=update, observe=observe, m0=stage)
        seconds.append(perf_counter() - begin)
        step += 1
        t = t_next
        particles.append(float(_local(content(u))))
        solves.append(info)
        if every and step % every == 0:
            save_step(out/"history"/f"step-{step:08d}", resolution, u, step=step, time=t,
                      wall_law=physical["wall_law"], case_id=case_id)
    (out/"owners").mkdir(exist_ok=True)
    _write_rows(out/"owners", resolution, dict(U=u), name="state")
    summary = out/"result.json"
    write_json(summary, dict(time=t, steps=step, dt=dt, start_step=start, start_time=start_time,
                             step_seconds=seconds, particles=particles, solves=solves,
                             positivity_bound=_bound_record(bound, resolution.plan)))
    return {"owner_state": out/"owners", "summary": summary}, 0
