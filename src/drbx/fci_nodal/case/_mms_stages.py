"""Load a built case, generate manufactured data and evolve the owner-local solution."""

from functools import cache
from time import perf_counter

from ._wall_data import CHI, D
from ._receipts import write_json
from ..options import DEFAULT_AMPERE_PRECONDITIONER

TARGET_TIMES = [6.905965144396657e-4, .005]


def _local(value):
    return value.addressable_data(0) if hasattr(value,"addressable_data") and not value.is_fully_addressable else value


def _raise_stage_error(aux):
    if int(_local(aux["invalid_records"])):
        raise ArithmeticError("Invalid coupled owner Q record")
    raise ArithmeticError("Coupled owner solve did not converge")


def _check_stage(aux):
    if not bool(_local(aux["stage_ok"])):
        _raise_stage_error(aux)


def _solver_scalars(aux):
    """Materialize a full report for a standalone evaluation."""
    import numpy as np

    _check_stage(aux)
    return {name: {key: np.asarray(_local(value)).item() for key,value in aux[name].items()}
            for name in ("ampere", "polarization")}


def _flush_reports(pending, stages):
    """Read only accepted MMS diagnostics, batched by field on the local device."""
    if not pending:
        return
    import jax
    import jax.numpy as jnp

    rows = [stage for step in pending for stage in step]
    columns = jax.tree.map(lambda *values: jnp.stack(values), *rows)
    host = jax.device_get(columns)
    for step in range(len(pending)):
        stages.append([jax.tree.map(lambda column: column[i].item(), host)
                       for i in range(3*step, 3*step+3)])
    pending.clear()


def _with_root_recovery(action, recover):
    """One host decision on success. A root retry takes precedence over other errors."""
    def evaluate(*args, **kwargs):
        result, aux = action(*args, **kwargs)
        if not bool(_local(aux["stage_ok"])):
            if not bool(_local(aux["needs_root_recovery"])):
                _raise_stage_error(aux)
            result, aux = recover(*args, **kwargs)
            _check_stage(aux)
        return result, aux
    return evaluate


def _write_rows(out, resolution, arrays, *, name):
    import numpy as np

    q = resolution.q
    shards = {key:{shard.device:shard.data for shard in array.addressable_shards}
              for key,array in arrays.items()}
    for owner,device in enumerate(q.mesh.devices.flat):
        if owner not in q.nodes.ids_by_owner:
            continue
        root = out/f"owner{owner:04d}"
        root.mkdir(exist_ok=True)
        ids = q.nodes.ids_by_owner[owner]
        keep = ids >= 0
        rows = {key:np.asarray(value[device])[keep] for key,value in shards.items()}
        if name == "state":
            np.save(root/"node_ids.npy", ids[keep], allow_pickle=False)
            np.save(root/"nodal_state.npy", rows["U"], allow_pickle=False)
        else:
            np.savez(root/"static_rhs.npz", **rows)


def _gpus(jax, owners):
    try:
        devices = jax.devices("gpu")
    except RuntimeError:
        devices = []
    if len(devices) < owners:
        raise ValueError(f"{owners} owner(s) need {owners} visible GPU(s); JAX sees {len(devices)}. "
                         "Select visible GPUs and use a GPU build matching the installed JAX version.")
    return tuple(devices[:owners])


def run(options, out, inputs, *, rank=None):
    started = perf_counter()

    import json
    import os

    import jax
    import jax.numpy as jnp
    import numpy as np

    devices = _gpus(jax, options["runtime"].owner_count) if options.get("device") == "gpu" else None

    from .storage import CaseReader
    from ...runtime._mms_resources import emit_mms_resources
    from ..drb import Switches
    from ..drb.owner_load import load_case_resolution
    from ..drb.owner_operator import owner_actions, owner_step, owner_timestep, state_valid
    from ..mms.prepare import prepare_case_rows
    from ..mms.error_report import merge_reports, owner_masks, owner_partials, owner_weights, target_partials
    from ..mms.evolved import owner_stage
    from ..mms.restart import CHECKPOINT_DIR, Checkpoint, Paused

    runtime = options["runtime"]
    log = print if rank is None or rank["owner"] == 0 else lambda *args, **kwargs: None
    preconditioner = options.get("ampere_preconditioner", DEFAULT_AMPERE_PRECONDITIONER)
    solve = dict(stage_status_only=True, ampere_rtol=options.get("ampere_rtol"), ampere_preconditioner=preconditioner)
    with CaseReader(inputs["case"]) as reader:
        expected_id = rank["case_id"] if rank is not None else inputs.get("case_id")
        if expected_id is not None and expected_id != reader.case_id:
            raise ValueError("The selected case changed before the MMS run")
        case_id = reader.case_id
        n, parts = reader.metadata["resolution"], reader.metadata["owners"]
        first = options.get("stop_after_first",False)
        if first:
            runtime.check_first_milestone(n)
        if rank is not None:
            devices = sorted(jax.devices("cpu"),key=lambda d:(d.process_index,d.id))
            if ([d.process_index for d in devices]!=list(range(parts))
                    or jax.process_index()!=rank["owner"] or jax.local_device_count()!=1):
                raise ValueError("Expected one CPU device per owner in global rank order")
        platform = devices[0].platform if devices else "cpu"
        log(f"MMS N={n}, {parts} owner(s), {platform}, Ampère {preconditioner}: load operators", flush=True)
        wall_law = options["wall_law"]
        resolution = load_case_resolution(
            reader, runtime, devices=devices, mms=True, ampere_preconditioner=preconditioner,
            wall_law=wall_law,
        )
        if (selection := inputs.get("device_selection")) is not None and (rank is None or rank["owner"] == 0):
            emit_mms_resources(resolution.q.mesh, parts, selection, ranked=rank is not None)
        log("MMS operators ready", flush=True)
        max_steps = options.get("max_steps")
        if max_steps is not None and max_steps<0:
            raise ValueError("max_steps must be nonnegative")
        log("MMS prepare manufactured data", flush=True)
        data, launches = prepare_case_rows(resolution,reader,inputs["mms_reference"],wall_law=wall_law,
            field_profile=options["field_profile"],chi=CHI,diffusion=D)
    if rank is not None:
        from ..drb.rank_runtime import verify_replicas
        verify_replicas(resolution.q.mesh,(resolution.plan,resolution.q.arrays(),data),
                        metadata=(runtime,resolution.slabs,resolution.wall_grid,resolution.plan.opts))
    stage = owner_stage(resolution,data,wall_law=wall_law)
    switches = Switches(em="on",wall=wall_law)
    chunk = options.get("face_record_chunk")
    # Optimistic roots on every device: 20 % of the CPU RHS at resolution 32, bracketed recovery when a root fails.
    raw,force,update = owner_actions(
        resolution, switches=switches, face_record_chunk=chunk, optimistic_recovery=True, **solve,
    )
    recoveries = 0

    @cache
    def full_actions():
        return owner_actions(resolution, switches=switches, face_record_chunk=chunk, **solve)

    def recover(index, *args):
        nonlocal recoveries
        recoveries += 1
        return full_actions()[index](*args)

    raw = _with_root_recovery(raw, lambda *args: recover(0, *args))
    force = _with_root_recovery(force, lambda *args: recover(1, *args))
    outputs = out/"owners"
    outputs.mkdir(exist_ok=True)
    stats = {"stages":[]}
    pending = []
    if options.get("capture_static_rhs"):
        log("MMS compile and evaluate static RHS", flush=True)
        manufactured = stage(TARGET_TIMES[0])
        r,r_aux = jax.block_until_ready(raw(manufactured.exact,manufactured.wall))
        f,f_aux = jax.block_until_ready(force(manufactured.exact,manufactured))
        stats.update(static=_solver_scalars(r_aux), static_forced=_solver_scalars(f_aux))
        _write_rows(outputs,resolution,dict(rhs=r,rhs_manufactured=f),name="rhs")
        log("MMS static RHS ready", flush=True)

    first_rhs = True
    rhs_stage = 0

    def rhs(u,m):
        nonlocal first_rhs, rhs_stage, guesses
        rhs_stage += 1
        action = "compile and evaluate" if first_rhs else "evaluate"
        log(f"MMS step {steps + 1}, stage {rhs_stage}/3: {action} RHS", flush=True)
        result, aux = force(u,m,guesses)
        if first_rhs:
            log("MMS first stage RHS ready", flush=True)
            first_rhs = False
        status = jax.tree.map(_local, {key: aux[key] for key in ("ampere", "polarization")})
        # Reuse only the successful evaluation, including any root retry.
        guesses = (aux["A"], aux["psi"])
        return result, status

    def observe(valid):
        if not bool(_local(valid)):
            raise ArithmeticError("Nonfinite or nonpositive owner MMS state")

    log("MMS compile timestep bound and prepare initial stage", flush=True)
    bound,dt = owner_timestep(resolution)
    dt = float(_local(dt)) * options.get("dt_scale", 1.0)
    bound = {name:np.asarray(_local(value)).tolist() for name,value in bound.items()}
    targets = TARGET_TIMES[:1] if first else TARGET_TIMES
    masks = owner_masks(resolution, launches)
    weights = owner_weights(resolution)
    report = dict(geometry=[owner_partials(h, *masks[owner]) for owner, h in weights.items()],
                  targets=[], seconds=[])
    checkpoint = restored = None
    controls = {}
    if rank is None and parts == 1 and (invocation := options.get("checkpoint")) is not None:
        controls = invocation["controls"]
        started = invocation.get("started", started)
        checkpoint = Checkpoint(out/CHECKPOINT_DIR, dict(
            options=invocation["options"], case_id=case_id,
            precision="float64" if jax.config.x64_enabled else "float32",
            jax_version=jax.__version__, threads=os.environ.get("NPROC")))
        restored = checkpoint.load()
    bounds = dict(dt=dt, positivity_bound=bound)
    if restored is None:
        t, cache_time, steps = 0., 0., 0
        m0 = stage(cache_time)
        u = m0.exact
        # Use the same compiled stage for the first step and all later steps.
        guesses = (jnp.zeros_like(u[:, 0]),) * 2
    else:
        saved, progress = restored
        if json.dumps(progress["bounds"], sort_keys=True) != json.dumps(bounds, sort_keys=True):
            raise ValueError("MMS checkpoint time step or positivity bound differs")
        t, cache_time, steps = (progress[key] for key in ("time", "cache_time", "steps"))
        m0 = stage(cache_time)
        if saved.shape != (len(m0.exact), m0.exact.shape[1] + 2) or saved.dtype != m0.exact.dtype:
            raise ValueError("MMS checkpoint state shape or precision differs")
        restored_rows = jax.device_put(saved, m0.exact.sharding)
        u = restored_rows[:, :-2]
        guesses = (restored_rows[:, -2], restored_rows[:, -1])
        stats["stages"] = progress["stages"]
        report.update(targets=progress["targets"], seconds=progress["seconds"])
    observe(jax.jit(state_valid)(u))  # Initial or restored state. The stepper checks each new stage and accepted state.
    start_step = steps
    longest = max(report["seconds"], default=0.)
    interval = controls.get("checkpoint_interval_seconds", 600.)
    next_checkpoint = started+interval
    wall_budget = controls.get("segment_wall_seconds", float("inf"))
    segment_steps = controls.get("segment_steps", float("inf"))
    while t<targets[-1]-2e-15 and (max_steps is None or steps<max_steps):
        target = next(x for x in targets if x>t+2e-15)
        h = min(dt,target-t)
        if t + h <= t:
            raise ValueError("dt_scale is too small to advance the MMS clock")
        log(f"MMS step {steps + 1}: t={t:.6g}, dt={h:.6g}", flush=True)
        rhs_stage = 0
        begin = perf_counter()
        u,info,m0 = owner_step(rhs,u,t,h,prepare=stage,update=update,observe=observe,m0=m0)
        pending.append(info)
        if len(pending) >= 32:
            _flush_reports(pending, stats["stages"])
        report["seconds"].append(perf_counter()-begin)
        t += h
        cache_time = t
        steps += 1
        log(f"MMS step {steps} ready in {report['seconds'][-1]:.3f} s", flush=True)
        reached = abs(t-target)<2e-15
        if reached:
            log(f"MMS evaluate milestone at t={target:.6g}", flush=True)
            milestone = m0 if t == target else stage(target)
            t = target
            _, aux = jax.block_until_ready(raw(u,milestone.wall))
            partials = target_partials(resolution,weights,masks,u,milestone,data,t,aux)
            report["targets"].append(dict(time=t,steps=steps,partials=partials))
        if checkpoint is not None:
            now = perf_counter()
            longest = max(longest, report["seconds"][-1])
            finished = t >= targets[-1]-2e-15 or steps == max_steps
            pause = not finished and (steps-start_step >= segment_steps or now-started+1.5*longest > wall_budget)
            if reached or now >= next_checkpoint or pause or finished:
                _flush_reports(pending, stats["stages"])
                rows = jnp.column_stack((u, *guesses))
                checkpoint.save(rows, dict(time=t, cache_time=cache_time, steps=steps, bounds=bounds,
                                        stages=stats["stages"], targets=report["targets"], seconds=report["seconds"]))
                next_checkpoint = perf_counter()+interval
            if pause:
                log(f"MMS RHS evaluations using bracketed recovery: {recoveries}", flush=True)
                return Paused(t, steps), 0
    log(f"MMS RHS evaluations using bracketed recovery: {recoveries}", flush=True)
    _flush_reports(pending, stats["stages"])
    _write_rows(outputs,resolution,dict(U=u),name="state")
    info = dict(time=t,steps=steps,dt=dt,positivity_bound=bound,
                field_profile=options["field_profile"],solves=stats,edges=resolution.slabs.edges)
    if rank is not None:
        return info, report
    summary = out/"result.json"
    write_json(summary,info)
    errors = out/"mms_errors.json"
    write_json(errors,merge_reports([report],dt=dt,steps=steps))
    return {"owner_state":outputs,"summary":summary,"mms_errors":errors}, 0
