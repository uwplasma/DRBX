"""Stellarator turbulence movies: closed and open field lines.

Runs the multi-mode seeded four-field interchange model on the rotating-ellipse
stellarator flux tube twice (once with all field lines closed, once with a
toroidal limiter opening the outer flux surfaces into a scrape-off layer
drained by a Bohm sheath), renders a four-plane cross-section GIF for each,
and writes a summary figure comparing particle content and limiter flux.

For a short run of the limiter case without rendering the movies, use
``drbx run examples/inputs/stellarator_turbulence.toml``.

Run:

    PYTHONPATH=src python examples/stellarator/stellarator_turbulence.py

writes ``output/stellarator_turbulence/`` with two GIFs and a PNG.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib

matplotlib.use("Agg")
import numpy as np

from drbx.geometry import build_rotating_ellipse_geometry
from drbx.validation.publication_plotting import (
    load_or_run_stellarator_turbulence,
    render_rotating_ellipse_cross_section_movie,
    save_closed_vs_open_turbulence_summary,
)

_T0 = time.perf_counter()

# ----------------------------- PARAMETERS -----------------------------------
R0 = 3.0                 # torus major-radius offset
ELONGATION = 0.35        # ellipse deformation delta; aspect ratio (1+d)/(1-d)
NFP = 1                  # field periods: ellipse rotations per toroidal turn
IOTA = 0.9               # rotational transform of the helical field lines
LIMITER_RADIUS = 0.6     # flux surfaces with x > this hit the toroidal limiter
SHAPE = (20, 32, 12)     # (radial, poloidal, toroidal) cell-centered grid

DT = 2.0e-3              # RK4 timestep (normalized time units)
STEPS = 144              # number of RK4 steps
FRAME_STRIDE = 4         # record a movie frame every this many steps
SEED = 1                 # RNG seed for the random mode phases/amplitudes
AMPLITUDE = 0.08         # peak relative density perturbation
MODES = ((2, 1), (3, 2), (4, 1), (5, 3))  # seeded (poloidal m, toroidal n) modes

RHO_STAR = 1.0           # drift scale, sets the interchange drive strength
PHI_TOL = 5.0e-5         # GMRES tolerance of the potential solve
PHI_MAXITER = 100        # GMRES iteration limit of each solve
PHI_RESTART = 200        # GMRES restart length

UPSAMPLE = 4             # smooth rendering: interpolate the coarse grid
MOVIE_FPS = 10           # GIF frames per second
MOVIE_DPI = 88           # GIF resolution
OUTPUT_DIR = Path("output/stellarator_turbulence")
# ----------------------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("[geometry] building rotating-ellipse geometries (closed + limiter SOL)...")
closed_geometry = build_rotating_ellipse_geometry(SHAPE, r0=R0, elongation=ELONGATION, n_field_periods=NFP, iota=IOTA)
open_geometry = build_rotating_ellipse_geometry(
    SHAPE, r0=R0, elongation=ELONGATION, n_field_periods=NFP, iota=IOTA, limiter_radius=LIMITER_RADIUS
)
print(f"[geometry] shape={SHAPE}, open SOL beyond x > {LIMITER_RADIUS}")

SOLVER = {"modes": MODES, "rho_star": RHO_STAR, "phi_tol": PHI_TOL, "phi_maxiter": PHI_MAXITER,
          "phi_restart": PHI_RESTART}
closed = load_or_run_stellarator_turbulence(
    OUTPUT_DIR / "closed_frames.npz",
    closed_geometry,
    steps=STEPS,
    dt=DT,
    amplitude=AMPLITUDE,
    seed=SEED,
    sheath_sink=False,
    frame_stride=FRAME_STRIDE,
    **SOLVER,
)
open_run = load_or_run_stellarator_turbulence(
    OUTPUT_DIR / "open_frames.npz",
    open_geometry,
    steps=STEPS,
    dt=DT,
    amplitude=AMPLITUDE,
    seed=SEED,
    sheath_sink=True,
    frame_stride=FRAME_STRIDE,
    **SOLVER,
)

for label, run, geom, title in (
    ("closed", closed, closed_geometry, "Stellarator turbulence (closed field lines)"),
    ("open", open_run, open_geometry, "Stellarator SOL turbulence (open field lines)"),
):
    movie_path = render_rotating_ellipse_cross_section_movie(
        run,
        geom,
        title,
        OUTPUT_DIR / f"stellarator_turbulence_{label}.gif",
        r0=R0,
        elongation=ELONGATION,
        n_field_periods=NFP,
        upsample=UPSAMPLE,
        fps=MOVIE_FPS,
        dpi=MOVIE_DPI,
    )
    print(f"[movie] wrote {movie_path} ({movie_path.stat().st_size / 1e6:.1f} MB)")

summary_png = save_closed_vs_open_turbulence_summary(
    closed, open_run, OUTPUT_DIR / "stellarator_turbulence_summary.png"
)
(OUTPUT_DIR / "summary.json").write_text(
    json.dumps(
        {
            "steps": STEPS,
            "dt_max": DT,  # requested maximum; the stability limit can cap the step
            "closed_end_time": float(closed.times[-1]),
            "open_end_time": float(open_run.times[-1]),
            "shape": list(SHAPE),
            "limiter_radius": LIMITER_RADIUS,
            "closed_content_change": float(closed.particle_content[-1] - closed.particle_content[0]),
            "open_content_change": float(open_run.particle_content[-1] - open_run.particle_content[0]),
            "final_limiter_flux": float(open_run.target_flux[-1]),
            "closed_omega_max": float(np.abs(closed.omega_frames[-1]).max()),
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"[done] wrote {summary_png} and summary.json")
print(f"[time] total wall-clock {time.perf_counter() - _T0:.1f} s")
