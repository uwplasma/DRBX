"""3D stellarator renders: cutaway turbulence movie + closed/open field lines.

README movie: the defaults below (STEPS = 500, DT = 2e-3, FRAME_STRIDE = 10, colour scale from the
developed state). DT is the requested maximum step: the run ends at t = 1.0, with frames from
t = 0.04 on, only if the stability limit never lowers it. STEPS = 120 is a 1-2 minute preset.

Two three-dimensional views of the rotating-ellipse stellarator:

1. ``stellarator_3d_turbulence.gif``: a cutaway torus colored by the evolving
   turbulent density fluctuation from a multi-mode four-field run, with
   poloidal cross-section caps and an orbiting camera.
2. ``stellarator_3d_field_lines.png``: closed core field lines and limiter-open
   scrape-off-layer field lines on the same geometry.

To try the movie's closed-field model on a smaller grid, remove
``limiter_radius`` and set ``sheath_sink = false`` in a copy of
``examples/inputs/stellarator_turbulence.toml``. The deck runs the solver only.

Run:

    PYTHONPATH=src python examples/stellarator/stellarator_3d_render.py

writes ``output/stellarator_3d/``. Both are release-hosted, not committed.
"""

from __future__ import annotations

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
    render_rotating_ellipse_3d_movie,
    render_rotating_ellipse_field_lines,
)

_T0 = time.perf_counter()

# ----------------------------- PARAMETERS -----------------------------------
R0 = 3.0                 # torus major-radius offset
ELONGATION = 0.35        # ellipse deformation delta; aspect ratio (1+d)/(1-d)
NFP = 1                  # field periods: ellipse rotations per toroidal turn
IOTA = 0.9               # rotational transform of the helical field lines
X_MIN, X_MAX = 0.2, 1.0  # minor-radius label bounds of the flux tube
LIMITER_RADIUS = 0.6     # SOL boundary drawn in the field-line figure
SHAPE = (16, 32, 16)     # (radial, poloidal, toroidal) cell-centered grid

DT = 2.0e-3              # RK4 timestep (normalized time units)
STEPS = 500              # number of RK4 steps
FRAME_STRIDE = 10        # record a movie frame every this many steps
SEED = 1                 # RNG seed for the random mode phases/amplitudes
AMPLITUDE = 0.08         # peak relative density perturbation
MODES = ((2, 1), (3, 2), (4, 1), (5, 3))  # seeded (poloidal m, toroidal n) modes

RHO_STAR = 1.0           # drift scale, sets the interchange drive strength
PHI_TOL = 5.0e-5         # GMRES tolerance of the potential solve
PHI_MAXITER = 100        # GMRES iteration limit of each solve
PHI_RESTART = 200        # GMRES restart length

WEDGE = 0.25 * 2.0 * np.pi          # cutaway opening angle
FINE_THETA, FINE_ZETA = 96, 120     # upsampled surface resolution
MOVIE_FPS = 9                       # GIF frames per second
MOVIE_DPI = 80                      # GIF resolution
OUTPUT_DIR = Path("output/stellarator_3d")
# ----------------------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("[figure] rendering closed/open field-line figure...")
field_lines_path = render_rotating_ellipse_field_lines(
    OUTPUT_DIR / "stellarator_3d_field_lines.png",
    r0=R0,
    elongation=ELONGATION,
    n_field_periods=NFP,
    iota=IOTA,
    x_max=X_MAX,
    limiter_radius=LIMITER_RADIUS,
    wedge=WEDGE,
)
print(f"[figure] wrote {field_lines_path}")

print("[geometry] building rotating-ellipse geometry...")
geometry = build_rotating_ellipse_geometry(
    SHAPE,
    r0=R0,
    x_min=X_MIN,
    x_max=X_MAX,
    elongation=ELONGATION,
    n_field_periods=NFP,
    iota=IOTA,
)

print(f"[run] loading or running {STEPS} four-field steps (dt={DT:g})...")
run = load_or_run_stellarator_turbulence(
    OUTPUT_DIR / "frames.npz",
    geometry,
    steps=STEPS,
    dt=DT,
    amplitude=AMPLITUDE,
    seed=SEED,
    sheath_sink=False,
    frame_stride=FRAME_STRIDE,
    modes=MODES, rho_star=RHO_STAR, phi_tol=PHI_TOL, phi_maxiter=PHI_MAXITER, phi_restart=PHI_RESTART,
)

print("[movie] rendering cutaway turbulence movie...")
movie_path = render_rotating_ellipse_3d_movie(
    run,
    geometry,
    OUTPUT_DIR / "stellarator_3d_turbulence.gif",
    r0=R0,
    elongation=ELONGATION,
    n_field_periods=NFP,
    x_min=X_MIN,
    x_max=X_MAX,
    wedge=WEDGE,
    fine_theta=FINE_THETA,
    fine_zeta=FINE_ZETA,
    fps=MOVIE_FPS,
    dpi=MOVIE_DPI,
)
print(f"[movie] wrote {movie_path} ({movie_path.stat().st_size / 1e6:.1f} MB)")
print(f"[time] total wall-clock {time.perf_counter() - _T0:.1f} s")
