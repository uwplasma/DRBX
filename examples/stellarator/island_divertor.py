"""B8 island divertor: magnetic topology and turbulence draining through it.

Three views of the analytic island-divertor field (sheared iota crossing the
2/3, 3/4, 4/5 rational surfaces with resonant perturbations):

1. a Poincare section showing closed core surfaces, island chains, and open
   edge field lines;
2. the outboard-midplane connection-length map; and
3. four-field turbulence draining through the emergent open-endpoint masks vs
   a closed reference.

For a smaller open-field run with two resonances and no plots, use
``drbx run examples/inputs/island_divertor.toml``.

Run:

    PYTHONPATH=src python examples/stellarator/island_divertor.py

writes ``output/island_divertor/island_divertor.png`` (release-hosted).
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

from drbx.geometry import (
    IslandDivertorField,
    build_island_divertor_geometry,
)
from drbx.native.stellarator_turbulence import run_stellarator_turbulence
from drbx.validation.publication_plotting import (
    compute_island_divertor_connection_map,
    save_island_divertor_figure,
    trace_island_divertor_poincare,
)

_T0 = time.perf_counter()

# ----------------------------- PARAMETERS -----------------------------------
SHAPE = (16, 24, 12)     # (radial, poloidal, toroidal) cell-centered grid
MASK_MAX_TRANSITS = 25   # field lines leaving within this many transits are open

DT = 2.0e-3              # RK4 timestep (normalized time units)
STEPS = 30               # number of RK4 steps per turbulence run
SEED = 2                 # RNG seed for the random mode phases/amplitudes
AMPLITUDE = 0.08         # peak relative density perturbation
MODES = ((2, 1), (3, 2), (4, 1), (5, 3))  # seeded (poloidal m, toroidal n) modes

RHO_STAR = 1.0           # drift scale, sets the interchange drive strength
PHI_TOL = 5.0e-5         # GMRES tolerance of the potential solve
PHI_MAXITER = 100        # GMRES iteration limit of each solve
PHI_RESTART = 200        # GMRES restart length

POINCARE_LINES = 120     # traced field lines in the Poincare section
POINCARE_TRANSITS = 600  # toroidal transits per traced line
POINCARE_STEPS = 64      # RK4 substeps per transit
CONNECTION_NX, CONNECTION_NTHETA = 150, 160  # connection-length map resolution
CONNECTION_MAX_TRANSITS = 60               # tracing cutoff for the map

OUTPUT_DIR = Path("output/island_divertor")
# ----------------------------------------------------------------------------

FIELD = IslandDivertorField()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("[topology] tracing Poincare section...")
sections = trace_island_divertor_poincare(
    FIELD, n_lines=POINCARE_LINES, transits=POINCARE_TRANSITS, steps=POINCARE_STEPS
)
print("[topology] computing connection-length map...")
x_map, theta_map, transits, is_open = compute_island_divertor_connection_map(
    FIELD, nx=CONNECTION_NX, ntheta=CONNECTION_NTHETA, max_transits=CONNECTION_MAX_TRANSITS
)

print("[geometry] building island-divertor geometries (closed reference + traced masks)...")
closed_geometry = build_island_divertor_geometry(SHAPE, field=FIELD)
open_geometry = build_island_divertor_geometry(
    SHAPE, field=FIELD, open_field_line_masks=True, mask_max_transits=MASK_MAX_TRANSITS
)

SOLVER = {"modes": MODES, "rho_star": RHO_STAR, "phi_tol": PHI_TOL, "phi_maxiter": PHI_MAXITER,
          "phi_restart": PHI_RESTART}
closed_run = run_stellarator_turbulence(
    closed_geometry, steps=STEPS, dt=DT, amplitude=AMPLITUDE, seed=SEED, sheath_sink=False, frame_stride=1, **SOLVER
)
open_run = run_stellarator_turbulence(
    open_geometry, steps=STEPS, dt=DT, amplitude=AMPLITUDE, seed=SEED, sheath_sink=True, frame_stride=1, **SOLVER
)

print("[figure] rendering the three-panel island-divertor figure...")
fig_path = save_island_divertor_figure(
    FIELD, sections, x_map, theta_map, transits, is_open, closed_run, open_run, OUTPUT_DIR / "island_divertor.png"
)

(OUTPUT_DIR / "summary.json").write_text(
    json.dumps(
        {
            "open_fraction_edge": float(is_open[x_map > 0.9].mean()),
            "open_fraction_core": float(is_open[x_map < 0.5].mean()),
            "median_edge_connection_transits": float(np.median(transits[(x_map[:, None] > 0.9) & is_open])),
            "dt_max": DT,  # requested maximum; the stability limit can cap the step
            "closed_end_time": float(closed_run.times[-1]),
            "open_end_time": float(open_run.times[-1]),
            "closed_content_change": float(closed_run.particle_content[-1] - closed_run.particle_content[0]),
            "open_content_change": float(open_run.particle_content[-1] - open_run.particle_content[0]),
            "final_divertor_flux": float(open_run.target_flux[-1]),
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"[done] wrote {fig_path} and summary.json")
print(f"[time] total wall-clock {time.perf_counter() - _T0:.1f} s")
