from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RestartBundle:
    case_name: str
    parity_mode: str
    component_labels: tuple[str, ...]
    current_time: float
    completed_steps: int
    configured_timestep: float
    state_variables: dict[str, np.ndarray]


def write_restart_bundle(
    bundle: RestartBundle,
    path: str | Path,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "__metadata__": np.asarray(
            json.dumps(
                {
                    "case_name": bundle.case_name,
                    "parity_mode": bundle.parity_mode,
                    "component_labels": list(bundle.component_labels),
                    "current_time": bundle.current_time,
                    "completed_steps": bundle.completed_steps,
                    "configured_timestep": bundle.configured_timestep,
                    "state_variables": sorted(bundle.state_variables),
                },
                sort_keys=True,
            ),
            dtype=np.str_,
        ),
    }
    for name, value in bundle.state_variables.items():
        payload[f"state:{name}"] = np.asarray(value)
    np.savez_compressed(target, **payload)
    return target


def load_restart_bundle(path: str | Path) -> RestartBundle:
    source = Path(path)
    with np.load(source, allow_pickle=False) as payload:
        metadata = json.loads(str(np.asarray(payload["__metadata__"]).item()))
        state_variables = {
            key.removeprefix("state:"): np.asarray(payload[key])
            for key in payload.files
            if key.startswith("state:")
        }
    return RestartBundle(
        case_name=str(metadata["case_name"]),
        parity_mode=str(metadata["parity_mode"]),
        component_labels=tuple(str(value) for value in metadata["component_labels"]),
        current_time=float(metadata["current_time"]),
        completed_steps=int(metadata["completed_steps"]),
        configured_timestep=float(metadata["configured_timestep"]),
        state_variables=state_variables,
    )


def build_run_log_payload(
    *,
    input_file: str | Path,
    case_name: str,
    parity_mode: str,
    capability_tier: str,
    component_labels: tuple[str, ...],
    time_points: tuple[float, ...],
    dimensions: Mapping[str, int],
    compare_variables: tuple[str, ...],
    restart_supported: bool,
    outputs: Mapping[str, str],
    variable_summaries: Mapping[str, Any],
    run_configuration: Mapping[str, Any] | None = None,
    restart_info: Mapping[str, Any] | None = None,
    events: tuple[Mapping[str, Any], ...] | None = None,
) -> dict[str, Any]:
    payload = {
        "input_file": str(input_file),
        "case_name": case_name,
        "parity_mode": parity_mode,
        "capability_tier": capability_tier,
        "component_labels": list(component_labels),
        "time_points": list(time_points),
        "dimensions": dict(dimensions),
        "compare_variables": list(compare_variables),
        "restart_supported": bool(restart_supported),
        "outputs": dict(outputs),
        "variable_summaries": dict(variable_summaries),
    }
    if run_configuration is not None:
        payload["run_configuration"] = dict(run_configuration)
    if restart_info is not None:
        payload["restart_info"] = dict(restart_info)
    if events is not None:
        rendered_events = [dict(event) for event in events]
        payload["events"] = rendered_events
        payload["event_count"] = len(rendered_events)
        payload["event_stages"] = [str(event.get("stage", "")) for event in rendered_events]
    return payload


def write_run_log_payload(payload: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(payload), indent=2, sort_keys=True), encoding="utf-8")
    return target


def format_run_log_text(payload: Mapping[str, Any]) -> str:
    outputs = payload.get("outputs", {})
    output_lines = "\n".join(f"  - {name}: {value}" for name, value in outputs.items()) if outputs else "  - (none)"
    time_points = payload.get("time_points", [])
    if time_points:
        time_line = f"{time_points[0]} -> {time_points[-1]} ({len(time_points)} stored states)"
    else:
        time_line = "(none)"
    components = ", ".join(payload.get("component_labels", [])) or "(none)"
    compare_variables = ", ".join(payload.get("compare_variables", [])) or "(none)"
    run_configuration = payload.get("run_configuration", {})
    restart_info = payload.get("restart_info", {})
    mesh = run_configuration.get("mesh", {})
    solver = run_configuration.get("solver", {})
    time_cfg = run_configuration.get("time", {})
    runtime_cfg = run_configuration.get("runtime", {})
    runtime_cfg = run_configuration.get("runtime", {})
    restart_lines = []
    if restart_info:
        for key in ("loaded_from", "start_time", "input_completed_steps", "requested_additional_steps", "saved_completed_steps"):
            if key in restart_info:
                restart_lines.append(f"  - {key}: {restart_info[key]}")
    restart_block = "\n".join(restart_lines) if restart_lines else "  - (fresh run)"
    return (
        f"Run Summary\n"
        f"  input: {payload.get('input_file')}\n"
        f"  case: {payload.get('case_name')}\n"
        f"  mode: {payload.get('parity_mode')}\n"
        f"  capability tier: {payload.get('capability_tier', '(unknown)')}\n"
        f"  precision: {runtime_cfg.get('precision', '(default)')}\n"
        f"  configured nout/timestep: {time_cfg.get('nout', '(unknown)')} / {time_cfg.get('timestep', '(unknown)')}\n"
        f"  runtime: precision={runtime_cfg.get('precision', '(default)')}, backend={runtime_cfg.get('backend', '(unknown)')}, device={runtime_cfg.get('device', '(unknown)')}, elapsed={runtime_cfg.get('elapsed_seconds', '(unknown)')}\n"
        f"  mesh: nx={mesh.get('nx', '(unknown)')}, ny={mesh.get('ny', '(unknown)')}, nz={mesh.get('nz', '(unknown)')}, file={mesh.get('file', '<analytic mesh>')}\n"
        f"  solver: type={solver.get('type', '<native default>')}, mxstep={solver.get('mxstep', '(unknown)')}, rtol={solver.get('rtol', '(unknown)')}, atol={solver.get('atol', '(unknown)')}\n"
        f"  components: {components}\n"
        f"  compare variables: {compare_variables}\n"
        f"  dimensions: {payload.get('dimensions')}\n"
        f"  time: {time_line}\n"
        f"  events: {payload.get('event_count', 0)}\n"
        f"  restart supported: {'yes' if payload.get('restart_supported') else 'no'}\n"
        f"  restart:\n{restart_block}\n"
        f"  outputs:\n{output_lines}"
    )


def print_run_log(payload: Mapping[str, Any], *, verbosity: str = "summary") -> None:
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
    except Exception:
        print(format_run_log_text(payload))
        return

    console = Console()
    run_configuration = payload.get("run_configuration", {})
    restart_info = payload.get("restart_info", {})
    mesh = run_configuration.get("mesh", {})
    solver = run_configuration.get("solver", {})
    time_cfg = run_configuration.get("time", {})
    runtime_cfg = run_configuration.get("runtime", {})

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold cyan")
    summary.add_column()
    summary.add_row("input", str(payload.get("input_file")))
    summary.add_row("case", str(payload.get("case_name")))
    summary.add_row("mode", str(payload.get("parity_mode")))
    summary.add_row("tier", str(payload.get("capability_tier", "(unknown)")))
    summary.add_row("precision", str(runtime_cfg.get("precision", "(default)")))
    summary.add_row("backend", str(runtime_cfg.get("backend", "(unknown)")))
    summary.add_row("device", str(runtime_cfg.get("device", "(unknown)")))
    summary.add_row(
        "elapsed",
        "(unknown)" if runtime_cfg.get("elapsed_seconds") is None else f"{float(runtime_cfg['elapsed_seconds']):.3f} s",
    )
    summary.add_row("cache", str(runtime_cfg.get("compilation_cache_dir", "(none)")))
    summary.add_row("time", f"{time_cfg.get('nout', '(unknown)')} outputs, dt={time_cfg.get('timestep', '(unknown)')}")
    summary.add_row(
        "mesh",
        f"nx={mesh.get('nx', '(unknown)')}, ny={mesh.get('ny', '(unknown)')}, nz={mesh.get('nz', '(unknown)')}, file={mesh.get('file', '<analytic mesh>')}",
    )
    summary.add_row(
        "solver",
        f"type={solver.get('type', '<native default>')}, mxstep={solver.get('mxstep', '(unknown)')}, rtol={solver.get('rtol', '(unknown)')}, atol={solver.get('atol', '(unknown)')}",
    )
    summary.add_row("components", ", ".join(payload.get("component_labels", [])) or "(none)")
    summary.add_row("compare vars", ", ".join(payload.get("compare_variables", [])) or "(none)")
    summary.add_row("dimensions", json.dumps(payload.get("dimensions", {}), sort_keys=True))
    summary.add_row("events", str(payload.get("event_count", 0)))
    summary.add_row("restart", "yes" if payload.get("restart_supported") else "no")

    outputs = Table(title="Outputs", show_header=True, header_style="bold magenta")
    outputs.add_column("artifact")
    outputs.add_column("path")
    for name, value in payload.get("outputs", {}).items():
        outputs.add_row(str(name), str(value))

    restart_table = Table(title="Restart Provenance", show_header=True, header_style="bold magenta")
    restart_table.add_column("field")
    restart_table.add_column("value")
    if restart_info:
        for key in ("loaded_from", "start_time", "input_completed_steps", "requested_additional_steps", "saved_completed_steps"):
            if key in restart_info:
                restart_table.add_row(str(key), str(restart_info[key]))
    else:
        restart_table.add_row("state", "fresh run")

    variable_table = Table(title="Variable Summaries", show_header=True, header_style="bold magenta")
    variable_table.add_column("variable")
    variable_table.add_column("min", justify="right")
    variable_table.add_column("max", justify="right")
    variable_table.add_column("mean", justify="right")
    variable_table.add_column("delta", justify="right")
    for name, summary_payload in payload.get("variable_summaries", {}).items():
        delta = summary_payload.get("max_abs_delta_last_first")
        variable_table.add_row(
            str(name),
            f"{float(summary_payload.get('minimum', 0.0)):.6e}",
            f"{float(summary_payload.get('maximum', 0.0)):.6e}",
            f"{float(summary_payload.get('mean', 0.0)):.6e}",
            "(n/a)" if delta is None else f"{float(delta):.6e}",
        )

    console.print(Panel(summary, title="Run Summary", border_style="cyan"))
    console.print(outputs)
    if verbosity == "detailed":
        console.print(restart_table)
        console.print(variable_table)


def build_run_event(
    *,
    stage: str,
    message: str,
    elapsed_seconds: float | None = None,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "stage": stage,
        "message": message,
    }
    if elapsed_seconds is not None:
        event["elapsed_seconds"] = elapsed_seconds
    if details:
        event["details"] = {str(key): _jsonify_event_value(value) for key, value in details.items()}
    return event


def print_run_event(event: Mapping[str, Any], *, verbosity: str = "summary") -> None:
    try:
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
    except Exception:
        elapsed = event.get("elapsed_seconds")
        prefix = f"[{float(elapsed):8.3f}s] " if elapsed is not None else ""
        suffix = _format_event_summary_details(event)
        print(f"{prefix}{event.get('stage', 'event')}: {event.get('message', '')}{suffix}")
        details = event.get("details", {})
        if verbosity == "detailed" and isinstance(details, Mapping):
            for key, value in details.items():
                print(f"  - {key}: {value}")
        return

    console = Console()
    if verbosity != "detailed":
        elapsed = event.get("elapsed_seconds")
        prefix = f"[{float(elapsed):8.3f}s] " if elapsed is not None else ""
        suffix = _format_event_summary_details(event)
        console.print(f"{prefix}[bold blue]{event.get('stage', 'event')}[/bold blue]: {event.get('message', '')}{suffix}")
        return

    details = event.get("details", {})
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column()
    table.add_row("stage", str(event.get("stage", "")))
    table.add_row("message", str(event.get("message", "")))
    if event.get("elapsed_seconds") is not None:
        table.add_row("elapsed", f"{float(event['elapsed_seconds']):.3f} s")
    if isinstance(details, Mapping):
        for key, value in details.items():
            table.add_row(str(key), str(value))
    console.print(Panel(table, border_style="blue"))


def _format_event_summary_details(event: Mapping[str, Any]) -> str:
    details = event.get("details")
    if not isinstance(details, Mapping):
        return ""
    stage = str(event.get("stage", ""))
    if stage != "progress":
        return ""
    segments: list[str] = []
    interval_index = details.get("interval_index")
    steps = details.get("steps")
    if interval_index is not None and steps is not None:
        segments.append(f"interval {_format_count(interval_index)}/{_format_count(steps)}")
    fraction_complete = details.get("fraction_complete")
    if fraction_complete is not None:
        try:
            segments.append(f"{100.0 * float(fraction_complete):.1f}%")
        except (TypeError, ValueError):
            pass
    solver_mode = details.get("solver_mode")
    if solver_mode is not None:
        segments.append(f"mode {solver_mode}")
    accepted_dt = details.get("accepted_dt")
    if accepted_dt is not None:
        try:
            segments.append(f"dt {float(accepted_dt):.3g}")
        except (TypeError, ValueError):
            pass
    if bool(details.get("live_progress", True)):
        eta = details.get("estimated_remaining_seconds")
        if eta is not None:
            try:
                segments.append(f"eta {_format_elapsed_seconds(float(eta))}")
            except (TypeError, ValueError):
                pass
    if not segments:
        return ""
    return f" ({', '.join(segments)})"


def _format_count(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:.3g}"


def _format_elapsed_seconds(value: float) -> str:
    seconds = max(float(value), 0.0)
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60.0)
    if minutes < 60.0:
        return f"{int(minutes)}m {rem:04.1f}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(minutes)}m"


def _jsonify_event_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonify_event_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify_event_value(item) for item in value]
    return value


def restart_segment_paths(case_name: str, output_dir: str | Path) -> dict[str, Path]:
    """Return standard summary, arrays, restart, and log artifact paths for one CLI run."""

    root = Path(output_dir)
    return {
        "summary": root / f"{case_name}_summary.json",
        "arrays": root / f"{case_name}_arrays.npz",
        "restart": root / f"{case_name}_restart.npz",
        "log": root / f"{case_name}_run_log.json",
    }


def _validate_history_segment(payload: Mapping[str, Any], label: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    times = np.asarray(payload["time_points"], dtype=np.float64)
    if times.ndim != 1 or times.size == 0:
        raise ValueError(f"{label} time_points must be a nonempty 1-D array, got shape {times.shape}")
    if not np.all(np.isfinite(times)):
        raise ValueError(f"{label} time_points must be finite")
    if times.size > 1 and not np.all(np.diff(times) > 0.0):
        raise ValueError(f"{label} time_points must be strictly increasing")
    variables: dict[str, np.ndarray] = {}
    for name, raw in payload["variables"].items():
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[0] != times.size:
            raise ValueError(
                f"{label} variable {name!r} leading axis ({arr.shape}) must match time_points length ({times.size})"
            )
        variables[name] = arr
    return times, variables


def stitch_portable_histories(
    first_payload: Mapping[str, Any],
    resumed_payload: Mapping[str, Any],
    *,
    case_name: str | None = None,
) -> dict[str, Any]:
    """Concatenate sequential portable array payloads sharing an exact restart seam."""

    first_times, first_vars = _validate_history_segment(first_payload, "first_payload")
    resumed_times, resumed_vars = _validate_history_segment(resumed_payload, "resumed_payload")
    if set(first_vars) != set(resumed_vars):
        raise ValueError(
            f"variable keys mismatch between segments: {sorted(first_vars)} vs {sorted(resumed_vars)}"
        )
    if not np.isclose(resumed_times[0], first_times[-1], rtol=1e-12, atol=1e-12):
        raise ValueError(
            f"segments must share an exact restart seam: first ends at {first_times[-1]!r}, "
            f"resumed starts at {resumed_times[0]!r}"
        )

    stitched_times = np.concatenate([first_times, resumed_times[1:]], axis=0)
    stitched_variables: dict[str, np.ndarray] = {
        name: np.concatenate([first_vars[name], resumed_vars[name][1:]], axis=0)
        for name in first_vars
    }
    stitched = dict(first_payload)
    if case_name is not None:
        stitched["case_name"] = case_name
    stitched["time_points"] = stitched_times.tolist()
    stitched["variables"] = stitched_variables
    stitched["effective_output_points"] = int(stitched_times.size)
    return stitched
