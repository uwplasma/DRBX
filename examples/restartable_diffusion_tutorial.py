"""Tutorial: run, restart, and QA a native diffusion case end to end.

The script writes a TOML input deck from the constants below, then drives the
public ``drbx`` CLI entry point three times:

1. a fresh run of ``FIRST_NOUT`` output steps (summary/arrays/restart/log files);
2. a resumed run that continues ``RESUME_NOUT`` more steps from the saved
   restart bundle; and
3. an uninterrupted reference run of ``FIRST_NOUT + RESUME_NOUT`` steps.

It then stitches the first and resumed histories, verifies them against the
uninterrupted reference, and renders Matplotlib QA artifacts under ``OUTPUT_ROOT``.

For the same default diffusion problem without the plots, follow the run
and resume commands in ``examples/inputs/restartable_diffusion.toml``.

Run from the repository root:

    PYTHONPATH=src python examples/restartable_diffusion_tutorial.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from drbx.cli import main as cli_main
from drbx.native.deck_runner import (
    build_portable_array_payload,
    load_portable_array_payload,
    write_portable_array_payload,
)
from drbx.runtime import (
    load_restart_bundle,
    restart_segment_paths,
    stitch_portable_histories,
)
from drbx.validation.publication_plotting import save_restart_qa_plots

# ---- PARAMETERS ----
CASE_NAME = "restartable_diffusion"  # prefix of every generated artifact
OUTPUT_ROOT = Path("docs/data/restartable_diffusion_demo_artifacts")  # artifact root (cwd-relative)
NX = 16                    # radial grid points
NY = 24                    # poloidal grid points
NZ = 1                     # toroidal planes (1 = thin 2D case)
TIMESTEP = 5.0             # time between output points
FIRST_NOUT = 3             # output steps in the first (interrupted) segment
RESUME_NOUT = 2            # output steps continued from the restart bundle
PRECISION = "float64"      # [runtime] precision written into the deck
CLI_PRECISION_OVERRIDE: str | None = None  # e.g. "float32" to exercise the --precision CLI flag
DIFFUSION_COEFFICIENT = 2.0  # anomalous_D of the hydrogen species
DX_EXPRESSION = "0.0075 + 0.005*x"  # spatially varying radial spacing
DY_EXPRESSION = "0.01"     # poloidal spacing
DZ_EXPRESSION = "0.01"     # toroidal spacing
DENSITY_FUNCTION = "1 + H(x - 0.25) * H(0.75-x) * exp(-(y-π)^2)"  # initial Nh
PRESSURE_FUNCTION = "Nh:function"  # initial Ph references the density function
MAKE_MOVIE = True          # set False to skip the GIF (fastest QA loop)
MOVIE_FPS = 4              # GIF frame rate


def _run_segment(
    *,
    input_path: Path,
    case_name: str,
    output_dir: Path,
    restart_in: Path | None = None,
    resume_steps: int | None = None,
) -> dict[str, Path]:
    argv = [str(input_path), "--case-name", case_name, "--output-dir", str(output_dir)]
    if CLI_PRECISION_OVERRIDE is not None:
        argv.extend(["--precision", CLI_PRECISION_OVERRIDE])
    if restart_in is not None:
        argv.extend(["--restart-in", str(restart_in)])
    if resume_steps is not None:
        argv.extend(["--resume-steps", str(resume_steps)])
    print(f"  cli_argv: drbx {' '.join(argv)}")
    started = time.perf_counter()
    if (exit_code := cli_main(argv)) != 0:
        raise RuntimeError(f"drbx run failed for {case_name} with exit code {exit_code}")
    print(f"  {case_name} finished in {time.perf_counter() - started:.2f} s")
    return restart_segment_paths(case_name, output_dir)


# --- write the input deck ---------------------------------------------------------
wall_start = time.perf_counter()
print(f"Requested restartable diffusion demo: {CASE_NAME} ({NX}x{NY}x{NZ}, dt={TIMESTEP}, {PRECISION})")

input_dir = OUTPUT_ROOT / "input"
input_dir.mkdir(parents=True, exist_ok=True)
input_path = input_dir / "input.toml"
input_path.write_text(
    f"""[time]
nout = {FIRST_NOUT}
timestep = {TIMESTEP:g}

[runtime]
precision = "{PRECISION}"

[mesh]
nx = {NX}
ny = {NY}
nz = {NZ}
dx = {{ expr = "{DX_EXPRESSION}" }}
dy = {DY_EXPRESSION}
dz = {DZ_EXPRESSION}
J = 1

[solver]
mxstep = 1000

[model]
components = ["h"]

[species.h]
type = ["evolve_density", "evolve_pressure", "anomalous_diffusion"]
AA = 1
charge = 1
anomalous_D = {DIFFUSION_COEFFICIENT:g}
thermal_conduction = false

[fields.Nh]
function = {{ expr = "{DENSITY_FUNCTION}" }}
bndry_all = "neumann"

[fields.Ph]
function = {{ ref = "{PRESSURE_FUNCTION}" }}
bndry_all = "neumann"
""",
    encoding="utf-8",
)

# --- run fresh, resumed, and uninterrupted reference segments ---------------------
print("Run 1: fresh simulation")
first_paths = _run_segment(input_path=input_path, case_name=CASE_NAME, output_dir=OUTPUT_ROOT / "run_first")

print("Run 2: continue from restart bundle")
resumed_paths = _run_segment(
    input_path=input_path,
    case_name=f"{CASE_NAME}_resumed",
    output_dir=OUTPUT_ROOT / "run_resumed",
    restart_in=first_paths["restart"],
    resume_steps=RESUME_NOUT,
)

print("Run 3: uninterrupted reference for restart QA")
uninterrupted_paths = _run_segment(
    input_path=input_path,
    case_name=f"{CASE_NAME}_full",
    output_dir=OUTPUT_ROOT / "run_full",
    resume_steps=FIRST_NOUT + RESUME_NOUT,
)

# --- stitch histories and verify restart consistency ------------------------------
first_payload = load_portable_array_payload(first_paths["arrays"])
resumed_payload = load_portable_array_payload(resumed_paths["arrays"])
uninterrupted_payload = load_portable_array_payload(uninterrupted_paths["arrays"])
stitched_payload = stitch_portable_histories(first_payload, resumed_payload, case_name=f"{CASE_NAME}_stitched")

data_dir = OUTPUT_ROOT / "data"
data_dir.mkdir(parents=True, exist_ok=True)
combined_history_path = data_dir / f"{CASE_NAME}_combined_history.npz"
write_portable_array_payload(
    build_portable_array_payload(
        case_name=str(stitched_payload["case_name"]),
        parity_mode=str(stitched_payload["parity_mode"]),
        capability_tier=str(stitched_payload.get("capability_tier", "native_exact")),
        compare_variables=tuple(sorted(stitched_payload["variables"])),
        component_labels=tuple(stitched_payload.get("component_labels", [])),
        dimensions=stitched_payload.get("dimensions", {}),
        time_points=tuple(float(v) for v in stitched_payload["time_points"]),
        dataset_scalars=stitched_payload.get("dataset_scalars", {}),
        variables=stitched_payload["variables"],
        overrides=tuple(stitched_payload.get("overrides", [])),
        configured_nout=stitched_payload.get("configured_nout"),
        configured_timestep=stitched_payload.get("configured_timestep"),
        producer=str(stitched_payload.get("producer", "drbx")),
    ),
    combined_history_path,
)

restart_bundle = load_restart_bundle(first_paths["restart"])
max_abs_density_diff, max_abs_pressure_diff = (
    float(
        np.max(
            np.abs(
                np.asarray(stitched_payload["variables"][name], dtype=np.float64)
                - np.asarray(uninterrupted_payload["variables"][name], dtype=np.float64)
            )
        )
    )
    for name in ("Nh", "Ph")
)
analysis_path = data_dir / f"{CASE_NAME}_analysis.json"
analysis_path.write_text(
    json.dumps(
        {
            "case_name": CASE_NAME,
            "configured_precision": PRECISION,
            "cli_precision_override": CLI_PRECISION_OVERRIDE,
            "restart_case_name": restart_bundle.case_name,
            "first_segment_completed_steps": restart_bundle.completed_steps,
            "restart_current_time": restart_bundle.current_time,
            "stitched_time_points": stitched_payload["time_points"],
            "uninterrupted_time_points": uninterrupted_payload["time_points"],
            "max_abs_density_diff_vs_uninterrupted": max_abs_density_diff,
            "max_abs_pressure_diff_vs_uninterrupted": max_abs_pressure_diff,
        },
        indent=2,
        sort_keys=True,
    ),
    encoding="utf-8",
)
print(
    f"restart QA: max |Nh restarted-full| = {max_abs_density_diff:.3e}, "
    f"max |Ph restarted-full| = {max_abs_pressure_diff:.3e}"
)

# --- QA plots and summary ---------------------------------------------------------
plot_paths = save_restart_qa_plots(
    first_payload=first_payload,
    resumed_payload=resumed_payload,
    uninterrupted_payload=uninterrupted_payload,
    stitched_payload=stitched_payload,
    images_dir=OUTPUT_ROOT / "images",
    case_name=CASE_NAME,
    make_movie=MAKE_MOVIE,
    movies_dir=OUTPUT_ROOT / "movies",
    movie_fps=MOVIE_FPS,
)
print("\nGenerated artifacts")
for label, path in {
    "input_file": input_path,
    "combined_history": combined_history_path,
    "analysis_json": analysis_path,
    **plot_paths,
}.items():
    print(f"  {label}: {path}")
print(f"total wall time: {time.perf_counter() - wall_start:.1f} s")
