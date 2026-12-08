# DRBX

[![Tests](https://github.com/uwplasma/drbx/actions/workflows/test.yml/badge.svg)](https://github.com/uwplasma/drbx/actions/workflows/test.yml)
[![Docs](https://github.com/uwplasma/drbx/actions/workflows/docs.yml/badge.svg)](https://github.com/uwplasma/drbx/actions/workflows/docs.yml)
[![PyPI](https://img.shields.io/pypi/v/drbx.svg)](https://pypi.org/project/drbx/)
[![Coverage](https://github.com/uwplasma/drbx/actions/workflows/coverage.yml/badge.svg)](https://github.com/uwplasma/drbx/actions/workflows/coverage.yml)
[![Python](https://img.shields.io/pypi/pyversions/drbx.svg)](https://pypi.org/project/drbx/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![JAX](https://img.shields.io/badge/JAX-enabled-0a9396.svg)](https://jax.readthedocs.io/)

DRBX is a JAX code for drift-reduced Braginskii fluid simulations of edge and
scrape-off-layer (SOL) plasma turbulence. Parallel operators use the
flux-coordinate-independent (FCI) approach, so the same models run on closed
and open field lines in tokamak and non-axisymmetric stellarator geometry.
Every solver is written in JAX: steps are `jit`-compiled, and outputs can be
differentiated with respect to physical and geometric inputs.

- **Models:** Hasegawa-Wakatani, two- and four-field drift-reduced turbulence, optional electromagnetic terms (A_par, flutter, electron inertia), fluid neutrals with AMJUEL rates, a 1D divertor-leg model.
- **Geometry:** rotating-ellipse and shifted-torus stellarators, island divertors, and imported ESSOS coil fields and VMEC (VMEX) equilibria.
- **Gradients:** forward, reverse and checkpointed reverse mode, used for sensitivity, inverse design and control.
- **Runtime:** TOML-deck CLI, small Python API, restartable runs, multi-device `shard_map` stepping.

Documentation: [drbx.readthedocs.io](https://drbx.readthedocs.io/en/latest/).
Every section below names the script that produces its figure; run it from the
repository root.

## Install

```bash
pip install drbx
# or, from source:
git clone https://github.com/uwplasma/drbx && cd drbx && pip install -e .
```

Python 3.10 or newer. CPU JAX is installed by default; for a GPU, install the
matching JAX wheel following the
[JAX guide](https://docs.jax.dev/en/latest/installation.html). ESSOS coil
imports need `pip install "drbx[essos]"`; the 3D (PyVista, offscreen) renders in
the field-line and HSX examples need `pip install "drbx[viz]"`.

## Quick start

New to DRBX? **Tutorial: start here** -- [one page](docs/tutorial.md)
from a first run to a stellarator simulation and a gradient.

```bash
drbx inspect examples/inputs/restartable_diffusion.toml   # print the resolved plan
drbx run     examples/inputs/restartable_diffusion.toml   # run and write artifacts
```

From Python, a Hasegawa-Wakatani run is one function call, and its gradient
with respect to a physical parameter is one more:

```python
import jax, jax.numpy as jnp, numpy as np
from drbx.native.hasegawa_wakatani import HasegawaWakataniParameters, hw_grid, hw_run

grid = hw_grid(64, 2 * jnp.pi * 8)
rng = np.random.default_rng(0)
zeta0 = jnp.fft.fft2(jnp.asarray(1e-2 * rng.standard_normal((64, 64))))
n0 = jnp.fft.fft2(jnp.asarray(1e-2 * rng.standard_normal((64, 64))))

def density_energy(alpha):
    params = HasegawaWakataniParameters(adiabaticity=alpha, gradient=1.0)
    _, n = hw_run(zeta0, n0, grid, params, dt=5e-3, steps=200)
    return jnp.sum(jnp.abs(n) ** 2).real

print(jax.grad(density_energy)(1.0))   # d(energy)/d(adiabaticity) through 200 steps
```

## Running from a TOML deck

Every model also runs from a TOML deck, with no Python needed:

```bash
drbx inspect examples/inputs/hasegawa_wakatani.toml   # resolved plan, nothing runs
drbx run     examples/inputs/hasegawa_wakatani.toml   # run and write artifacts
```

The decks in [`examples/inputs/`](examples/inputs) cover Hasegawa-Wakatani, the
sheath SOL with recycling, the SD1D detachment leg, stellarator turbulence,
the differentiable FCI operators, restartable diffusion and the HSX filament.
Keys, defaults and outputs are listed in [docs/decks.md](docs/decks.md).

Examples are flat scripts: parameters at the top, then run and plot, writing
to `output/`. [`examples/model_selection_guide.py`](examples/model_selection_guide.py)
helps choose a model family, dimension and boundary conditions.

## Validation

<img src="docs/media/validation_overview.png" width="800" alt="Validation overview">

Each panel compares a component with an analytic or published reference.

| Component | Check | Reference | Result |
|---|---|---|---|
| FCI parallel gradient, parallel and perpendicular Laplacian | manufactured solution, 16^3 to 64^3 | exact derivatives | order 1.98, 1.98, 1.90 |
| Parallel-operator pair `(G, D)` | exact adjoint on a sheared FCI map | `D = -M^-1 G^T M` | residual 1e-16 |
| Shear-Alfven wave, electron inertia | frequency of the evolved RHS | `omega = k_par v_A / sqrt(1 + k_perp^2 d_e^2)` | within 2.5% |
| Drift-Alfven wave | frequency of the evolved RHS | eigenvalue of the linear system | within 0.5% |
| 1D plasma-neutral leg (AMJUEL) | target temperature, six densities | SD1D 13.6 eV scan (Dudson et al. 2019) | within 0.4% |
| HSX 16^3 with sheath and neutrals | wall-face ledger at t = 0.6 | integrated wall fluxes | particles 9e-5, energy 8e-4 of the wall loss |
| Reverse-mode gradient | 8 directional derivatives through an FGMRES solve | central differences | 2e-10 relative |

The gradient through three steps of the HSX 16^3 driver agrees with central differences to 2e-7 (`slow` test, not part of the figure). `PYTHONPATH=src:. python examples/validation_overview.py` regenerates the figure; the first run builds the HSX geometry (about 8 min) and the script takes about 6 min after that.

Each benchmark below also has a test and an example that regenerates its figure:

| Case | Anchor | What is checked |
|------|--------|-----------------|
| Method of manufactured solutions | Riva et al., *Phys. Plasmas* 21, 062301 (2014); Dudson et al. 23, 062303 (2016) | operator / 1D-fluid / FCI convergence order 2 |
| Resistive drift-wave dispersion | Dudson et al., *Comput. Phys. Commun.* 180, 1467 (2009) | growth rate and frequency vs analytic |
| Shear-Alfven wave dispersion | Stegmeir et al., *Phys. Plasmas* 26, 052517 (2019) | phase velocity vs analytic (with electron inertia) |
| Interchange / Rayleigh-Taylor | curvature-driven flute dispersion | growth rate vs `sqrt(g kappa) k_y/k` |
| FCI on non-axisymmetric geometry | Shanahan et al., *PPCF* 61, 025007 (2019) | parallel-operator MMS; grad vs finite difference 6e-11 |
| Rotating-ellipse FCI | Stegmeir et al., *Comput. Phys. Commun.* 198, 139 (2016) | second-order parallel gradient; shape-differentiable; seeded filament |
| Island-divertor field | Shanahan et al., *J. Plasma Phys.* 90 (2024) | island chains, stochastic edge, emergent open SOL |
| Open-field-line SOL | Stangeby, *The Plasma Boundary of Magnetic Fusion Devices* (2000) | target density half upstream; Bohm flux at the target face |
| Neutrals and recycling | Dudson et al., *Comput. Phys. Commun.* 296, 108991 (2024); AMJUEL | exact plasma-neutral particle and momentum conservation |
| SD1D 1D divertor leg | Dudson et al., *PPCF* 61, 065008 (2019) and its published dataset | 13.6 eV hydrogen scan, 800 cells: seven of eight densities within 0.35% in target T and 0.15% in target flux; ledgers closed |
| HSX scrape-off-layer filament (experimental) | HSX geometry; FCI construction of Stegmeir et al., *Comput. Phys. Commun.* 198, 139 (2016) | bitwise restart; equal GMRES counts on 1/2/4 devices; time order 1.8-1.9 (vorticity), 1.4-1.6 (n, T, Vi), 1.0-1.2 (phi, stiff electrons) |

More in [docs/validation_gallery.md](docs/validation_gallery.md).

## Drift-wave turbulence

The Hasegawa-Wakatani model on a doubly periodic plane: density-gradient-driven
drift waves saturate into turbulence with zonal flows. The adiabaticity
`alpha` sets the regime, from streamer-like transport at small `alpha` to
wave-like transport at large `alpha`. The movie is the default run (96x96 modes, t = 400, about 2 min on a laptop CPU), shown from t = 124, after the energy (right) saturates.

<img src="docs/media/drift_wave_turbulence.gif" width="700" alt="Drift-wave turbulence">

```bash
python examples/tokamak/drift_wave_turbulence.py
```

## Stellarator turbulence on FCI geometry

Four-field interchange turbulence (density, vorticity, and ion and electron
parallel velocity) on a rotating-ellipse stellarator, a torus whose
elliptical cross-section rotates with the toroidal angle. The movie is a
cutaway of density fluctuations on a flux surface and through the interior,
from a 500-step run (t = 1.0, 16x32x16 cells). The fluctuation (about 3% rms)
settles within t = 0.1 and the state stays quasi-steady; at this resolution it
shows low-order band structures rather than fine-scale turbulence. The script
also writes the closed and limiter-terminated open field lines of the same
geometry. About 7 min on a laptop CPU.

<img src="docs/media/stellarator_3d_turbulence.gif" width="700" alt="Stellarator turbulence in 3D">

```bash
python examples/stellarator/stellarator_3d_render.py
```

## Closed and open field lines

The same geometry supports a closed core and an open SOL. Beyond a toroidal
limiter the field lines (red) end on the limiter plate, where a Bohm sheath
drains the plasma; core field lines (blue) stay on flux surfaces. The movies
run the same multi-mode seed with all field lines closed and with the limiter
SOL, on four toroidal cross-sections. The script below writes the movies;
the 3D field-line render comes from `examples/stellarator/stellarator_3d_render.py`.

<img src="docs/media/stellarator_3d_field_lines.png" width="700" alt="Closed and open field lines in 3D">

<img src="docs/media/stellarator_turbulence_closed.webp" width="700" alt="Stellarator turbulence, all field lines closed">

<img src="docs/media/stellarator_turbulence_open.webp" width="700" alt="Stellarator turbulence with an open limiter SOL">

```bash
python examples/stellarator/stellarator_turbulence.py
```

## Electromagnetic four-field model

`[physics] electromagnetic = true` adds the parallel vector potential A_par to the
four-field model: Ampere's law is solved every right-hand-side evaluation, every
parallel gradient carries the magnetic flutter term `{A_par, f}/(rho_star B)`, and
the evolved electron velocity is the canonical momentum, which brings in electron
inertia. The default (`false`) is the electrostatic model, unchanged bit for bit.
The shear-Alfven wave follows `omega = k_par v_A / sqrt(1 + k_perp^2 d_e^2)` to
2.5% on a 12x3x16 slab, and the drift-Alfven wave in a density gradient to 0.24%
(left: measured against theory). The step costs about 2.5 times the electrostatic one (laptop CPU and RTX A4000). Also verified: the beta -> 0 limit (RHS difference 8.5e-9 at beta 1e-8, linear in beta), energy conservation over a wave period (0.55%) and a manufactured solution (order 2.1); the citations, numbers and figures are on the page [Electromagnetic model](docs/electromagnetic.md).

<img src="docs/media/electromagnetic_verification.png" width="700" alt="Electromagnetic verification">

<img src="docs/media/alfven_dispersion.png" width="700" alt="Alfven wave dispersion">

```bash
drbx run examples/inputs/electromagnetic_turbulence.toml
python examples/electromagnetic/alfven_dispersion.py
python examples/electromagnetic/electromagnetic_verification.py
python examples/electromagnetic/electromagnetic_turbulence.py
```

## FCI parallel gradient on the rotating ellipse

Parallel derivatives come from field-line tracing and interpolation on a grid
that is not field aligned. On the rotating-ellipse geometry (nested flux
surfaces, no wall), the parallel gradient b·∇f converges at second order
(measured orders 2.02 direct and 1.99 traced between 16^3 and 48^3). This
tests the bulk only; the wall, where FCI is harder, is not included. The
operator is differentiable with respect to the shape. About 40 s.

<img src="docs/media/rotating_ellipse_fci.png" width="700" alt="Rotating-ellipse FCI convergence">

```bash
python examples/stellarator/rotating_ellipse_fci.py
python examples/stellarator/fci_differentiable.py     # shape derivative of the operator
```

## Tilted planes: the FCI approach of the HSX backend

Classic FCI codes put the poloidal planes at fixed toroidal angles and trace
field lines from plane to plane. The HSX backend (`drbx.fci_braginskii`) keeps
the plane-to-plane field-line maps, but its logical planes (the `eta` index of
the geometry bundle) are wall-fitted surfaces: the boundary of every plane is
a vessel contour, and the planes are tilted and curved to follow the twisting
HSX cross-section. In the 32^3 bundle the toroidal angle of the cell centres
varies by about 9 degrees across one plane, almost the 11.25 degrees between
planes. The figure shows three consecutive planes (coloured), the
constant-angle planes of a classic grid at the same positions (black outlines)
and field lines traced through the coil field. Parallel
operators use field lines traced from each cell to the neighbouring plane
(mean traced length 0.27 m; about 3% of the forward maps end on the wall).

<img src="docs/media/hsx_fci_planes.png" width="800" alt="Tilted FCI planes of the HSX geometry">

```bash
PYTHONPATH=src python examples/stellarator/hsx_fci_planes.py   # needs the 32^3 bundle and drbx[viz]
```

## Island divertor

A sheared rotational transform with resonant perturbations forms island chains
and a stochastic edge. The open SOL is not imposed: multi-transit field-line
tracing marks the region of finite connection length, and the turbulence drains
through it. The Poincare section uses 120 field lines and 600 transits each.

<img src="docs/media/island_divertor.png" width="800" alt="Island divertor">

```bash
python examples/stellarator/island_divertor.py
```

## Imported stellarator fields

Field lines run on imported geometry. ESSOS coils give a Biot-Savart field;
traced lines are classified by Poincare crossings as closed (stay on a flux
surface) or open (leave the confined region). The same tracing is available for
VMEC `wout` files through VMEX. The figure shows the traced lines in 3D
and the Poincare section at phi = 0 (30 closed and 30 open lines, 16000 samples each). The 3D view is a PyVista render. Needs `drbx[essos,viz]`; about 3 min.

<img src="docs/media/closed_open_vacuum_poincare.png" width="700" alt="Closed and open field lines from ESSOS coils">

```bash
python examples/geometry-3D/essos-field-lines/closed_open_vacuum_poincare.py
```

Four-field turbulence on the Landreman-Paul precise-QA field
([`landreman_paul_turbulence.py`](examples/stellarator/landreman_paul_turbulence.py))
additionally needs the QA `wout` from an ESSOS checkout:
`DRBX_ESSOS_ROOT=/path/to/ESSOS python examples/stellarator/landreman_paul_turbulence.py`.

## Sheath-bounded SOL, neutrals and detachment

On open field lines, parallel transport to Bohm-sheath targets relaxes to the
two-point steady state (`examples/sol/open_sol_flux_tube.py`: target-to-upstream
density ratio 0.49; two-point theory gives 0.5). The Bohm condition is imposed on
the target face, where the flux uses |v| = max(|v_cell|, c_s), so the flow at the
sheath entrance is at least c_s by construction. The Mach number printed and
plotted is that of the last cell centre (0.94 here), half a cell upstream of the
face; it can be below 1. With the diffusive neutral of the 1D SOL model (AMJUEL ionization, recombination
and charge exchange) and recycling, raising the upstream density chokes the flow
into the sheath: the Mach number of the last cell falls through 1 between
upstream densities of 4 and 8 in normalized units, while the face keeps the
c_s floor and the target flux stays n c_s.

<img src="docs/media/recycling_sol.png" width="700" alt="Recycling SOL profiles and last-cell Mach number">

```bash
python examples/sol/recycling_sol.py      # under 10 s
```

The 1D divertor-leg model implements the SD1D equations (Dudson et al.,
*Plasma Phys. Control. Fusion* 61, 065008, 2019) and finds the steady state
with a Newton method. The movie steps through an upstream-density scan; the leg
is drawn with half-width proportional to the square root of the flux-tube area,
on a logarithmic distance-to-target axis, next to the target temperature and
flux against the published SD1D hydrogen-only 13.6 eV scan (800 cells).

<img src="docs/media/b6_detachment.gif" width="800" alt="Detachment scan against SD1D">

```bash
python examples/benchmarks/b6_detachment_sd1d.py      # about 1 min
```

The last density of the scan (7.5e19 m^-3, target at 3.4 eV) as a still:

<img src="docs/media/b6_detachment.png" width="800" alt="Divertor leg at the highest upstream density against SD1D">

Analysis: as the upstream density rises from 1.7 to 7.5e19 m^-3 the target
cools from 29 to 3 eV and the neutral density builds up in the last 0.1 m of
the leg, while the target particle flux keeps rising (hydrogen only: no flux
rollover without impurity radiation and excitation, which this model does not
include). Seven of the eight SD1D densities agree to within 0.35% in target
temperature and 0.15% in flux, with particle and power ledgers closed to 1e-9
or better. The eighth SD1D point is not a steady state in its restart data and
differs by about 10%.

## Fluid neutrals in 3D

The FCI backend evolves neutral density, parallel velocity and temperature
(`n_n`, `u_n`, `T_n`) with `neutrals = true`, coupled to the plasma through
ionisation, recombination and charge exchange from one AMJUEL 2020 rates module
shared with the 1D models, and returns the ion wall flux as neutrals with
`recycling = true`. The closure is valid for Knudsen number Kn <~ 0.3. Each
figure below has its generator in [`examples/neutrals/`](examples/neutrals);
the HSX and ledger figures read run output that the script directory does not
contain (the docstrings list the decks).

<img src="docs/media/fig4_rates.png" width="800" alt="AMJUEL rate coefficients against SD1D fits">

Ionisation, charge-exchange and recombination rate coefficients versus T_e from the single shared AMJUEL 2020 rates module (n_e = 1e19 m^-3, CX at T_eff = T_e), with the SD1D fits dashed. At 10 eV the SD1D fits are 0.59x the AMJUEL ionisation rate, 1.18x charge exchange and 1.02x recombination.

<img src="docs/media/fig2_slab.png" width="800" alt="Neutral penetration in a plasma slab">

Steady neutral profile entering a uniform plasma slab matches the analytic exp(-x/lambda), lambda = lambda_mfp / sqrt(nu_iz/nu), with a fitted/analytic length ratio of 1.002 at Kn = lambda_mfp/lambda = 0.09. A sweep over plasma temperature keeps the ratio within 0.7% for 0.003 <= Kn <= 0.24 and drops to 0.98 at Kn = 0.42 and 0.87 at Kn = 0.65, above the Kn ~ 0.3 closure limit.

<img src="docs/media/fig1_hsx_neutrals.png" width="800" alt="Fluid neutrals on the HSX poloidal section">

Neutral density, neutral temperature and Knudsen number on the phi = 0 (bean) poloidal section of the 32^3 HSX artifact at t = 0.18 L_ref/c_s0 (240 steps of the default fluid-neutral run with recycling, n0 = 1e19 m^-3), when the neutral inventory is growing by 3.2% over the last tenth of the run (down from 8% earlier). Neutrals reach a peak of 15.4e17 m^-3 with T_n of 4.9-14 eV, but Kn > 1 in 98% of neutral-bearing cells (median 2.7, Kn < 0.3 in 0.2%), so the fluid closure is outside its validity range at HSX edge parameters (cells with n_n < 1e15 m^-3 are masked).

<img src="docs/media/fig3_conservation.png" width="800" alt="Wall-face conservation ledger">

The independent wall-face ledger on the 16^3 HSX run (800 steps, t = 0.6) shows applied and wall-face rates agreeing per step to 1.3e-4 or better for particles, 5.7e-4 for electron energy and 1.9e-4 for ion energy (relative to the larger of the two), and particles closed to 9.5e-5 of the wall loss. Flux-form perpendicular diffusion reduces the final energy residual from 2.85e-3 to 0.76e-3 (W_e), 1.74e-3 to 0.33e-3 (W_i) and 3.98e-3 to 0.49e-3 in total (8.2x), in the run's normalised energy units.

```bash
python examples/neutrals/fig4_rates.py            # a few seconds
PYTHONPATH=src:. python examples/neutrals/fig2_slab.py             # about 1 min
python examples/neutrals/fig1_hsx_neutrals.py     # needs the 32^3 HSX run history
python examples/neutrals/fig3_conservation.py     # needs the 16^3 ledger logs
```

## Differentiable design and control

The steady-state solve is differentiated with the implicit-function theorem, so
a controller can use exact sensitivities. Newton steps on `dT_target/dn_upstream`
find the upstream density that gives a 10 eV target temperature in three
updates (200-cell grid, 2.706e19 m^-3, 10.0002 eV; about 2 min):

```bash
python examples/autodiff/detachment_control.py
```

<img src="docs/media/detachment_control.png" width="500" alt="Target-temperature error against Newton iteration">

Gradients also pass through nonlinear turbulence. Starting from saturated
Hasegawa-Wakatani turbulence at `alpha = 0.3`, a damped Newton iteration on
`ln(alpha)` (bottom right: the windowed flux objective and `alpha` over the
iterations) finds `alpha = 0.73`, which cuts the windowed flux by 4x. The
figure compares the two long independent runs to t = 250 (top: density at the
end; bottom left: flux traces and their means over the grey window). The
saturated fluxes are 1.00 and 0.31, a 3.2x reduction: the flux fluctuates by
about 25%, so the 4x target is met within the scatter of the short-window
objective. About 3 min.

<img src="docs/media/hasegawa_wakatani_optimization.png" width="650" alt="Hasegawa-Wakatani inverse design">

```bash
python examples/tokamak/hasegawa_wakatani_optimization.py
python examples/autodiff/differentiation_methods.py   # forward vs reverse vs checkpointed cost
```

Forward, reverse and checkpointed reverse mode give the same gradient at
different cost; the script measures which is cheapest for a given problem.
On an Apple M3 Max laptop CPU, 200 Hasegawa-Wakatani steps on 64x64 take 228 ms
forward, and one gradient costs 362 ms forward, 471 ms reverse and 560 ms
reverse with checkpointing; the three gradients agree to 6e-21.

<img src="docs/media/differentiation_methods.png" width="650" alt="Cost of forward, reverse and checkpointed reverse mode">

## Verification

`drbx.linear` linearizes a model about an equilibrium. The shear-Alfven
operator reproduces the analytic dispersion relation to 4e-16 (relative), and
the drift-wave operator is scanned in adiabaticity against the analytic
frequency and growth rate. Method-of-manufactured-solutions tests check
second-order convergence of the 1D fluid model and the FCI operators.

<img src="docs/media/linear_dispersion.png" width="700" alt="Linear dispersion">

```bash
python examples/benchmarks/linear_dispersion.py
pytest -n 2 -q tests/test_validation_fluid_1d_mms_convergence.py tests/test_mms_convergence.py
```


## Parallel performance

The two-field drift-reduced step runs across devices with `shard_map`, and every
device count gives the same result (checksums agree to 1e-10;
[`tests/test_fci_sharded_2field.py`](tests/test_fci_sharded_2field.py)). The
figure uses 512x256x32 cells (4.2 M) and 10 timed RK4 steps per device count,
with CPU devices pinned one core each on a 36-core Linux host that was shared
and heavily loaded (load average about 25): 8.0 s per step on one device and
2.0 s on 16 (4.0x, throughput 0.5 to 2.1 Mcell/s). An earlier run of the same script on a
256x128x32 grid (1.05 M cells) gave 6.2x at 16 shards. On a laptop one XLA device already
threads across all cores, so sharding gains little there. One NVIDIA A4000 ran
a 1.05M-cell step about 21x faster than a single CPU shard (measured by hand,
not reproduced by the script). The FCI operator and domain-decomposition stack
was contributed by Aiken Xie in [PR #3](https://github.com/uwplasma/drbx/pull/3).

<img src="docs/media/sharded_fci_step.png" width="800" alt="Sharded FCI step: time per step and throughput">

A recorded run of the same script on the 256x128x32 grid (1.05 M cells, not
re-measured here) gave 1.18 s per step on one shard and 0.27 s on 16 (4.5x);
the 6.2x quoted above comes from a different run on that grid.

<img src="docs/media/strong_scaling.png" width="800" alt="Strong scaling of the sharded FCI step on 1.05 M cells">

```bash
python examples/benchmarks/fci_sharded_strong_scaling.py
```

## HSX geometry and scrape-off-layer filament

*Scope:* experimental. The Bohm sheath wall closure is the default; fluid
neutrals (`n_n`, `u_n`, `T_n`) with wall recycling are optional
(`examples/inputs/hsx_fci_neutrals.toml`). The fluid closure needs
`Kn <~ 0.3`, and HSX edge cells are mostly `Kn >= 1`, so the neutral fields are
not a quantitative prediction there. Each step with the sheath on prints an
independent wall-flux conservation check (`[wall-step]`, `[wall-run]`).

The HSX geometry is built from the coils in
[`examples/inputs/hsx/coils.hsx`](examples/inputs/hsx/coils.hsx) (QHS currents)
and the vessel outline [`vessel_hsx_flare.txt`](examples/inputs/hsx/vessel_hsx_flare.txt).
The figure shows the coils (PyVista render), the boundary of the simulated
domain colored by |B| and the vessel; a Poincare section at phi = 0 traced
through the coil field (90 lines, about 320 toroidal turns each; blue points
stay inside the vessel, red diamonds mark lines that reach the wall); and the
connection length to the wall on the same plane.

<img src="docs/media/hsx_geometry.png" width="800" alt="HSX coils, Poincare section and connection length">

The `drbx.fci_braginskii` backend evolves a density filament in the
scrape-off layer up to the vessel wall. It uses a Bohm sheath wall closure by
default, with implicit Spitzer-Harm parallel conduction
(`parallel_conduction = "auto"`, on with the Bohm wall). Fluid neutrals (`n_n`,
`u_n`, `T_n`) with wall recycling are the neutral model when `neutrals = true`
and `recycling = true`; the deck keys are in [docs/decks.md](docs/decks.md) and
the geometry bundle is described in
[docs/fci_braginskii_hsx_backend.md](docs/fci_braginskii_hsx_backend.md). The
first run is `drbx run examples/inputs/hsx_fci_blob.toml`, which builds a 16^3
geometry from the shipped coils and vessel (about 4 min on a laptop). The default
HSX deck is verified to t = 0.6 at 16^3, and at 32^3 with
`sheath_potential = "current"` ([docs/plan.md](docs/plan.md), C3a).

The movie is the default 32^3 HSX deck with `sheath_potential = "current"` (800
steps, t = 0 to 0.6 in L_ref/c_s, about 40 min on a laptop CPU). It shows
n - 1, phi and the parallel flows Vi and Ve on four toroidal planes (rows from
top to bottom), each row on its own fixed colour scale (99.5th percentile of
|field| over the active cells). The seeded filament is a few percent of the
scale at t = 0; by t = 0.3 n - 1 is depleted in the wall layer, and Vi and Ve
carry alternating-sign structures confined to that layer.

<img src="docs/media/hsx_fci_blob.gif" width="700" alt="HSX filament: n - 1, phi, Vi and Ve on four toroidal planes">

The seeded filament on the 32^3 geometry: the HSX boundary coloured by |B|
with the initial filament, n - 1 at t = 0 and t = 0.15, and phi at t = 0.15 on
four toroidal planes.

<img src="docs/media/hsx_fci_blob.png" width="800" alt="HSX filament: n - 1 and phi on four toroidal planes">

```bash
python examples/stellarator/hsx_fci_blob_render.py   # runs the backend, then renders the geometry figure and the movie (drbx[viz])
```

## HPC and multi-device execution

One process steps the 3D fields over the devices it sees with `jax.shard_map`:
the GPUs of a node, or CPU devices set with `DRBX_HOST_DEVICE_COUNT`. Without
that variable XLA threads already use the cores. Stepping across processes
(several nodes) is opt-in and not yet validated.

| Parameter / Setting | Default | Purpose |
|---|---|---|
| `DRBX_HOST_DEVICE_COUNT` / `configure_jax_runtime(host_device_count=N)` | unset (XLA threads across cores) | Sets `--xla_force_host_platform_device_count=N` before JAX import for multi-core CPU `shard_map` stepping |
| `DRBX_PRECISION` / `--precision` (`float64` \| `float32`) | `float64` | Selects runtime floating-point precision |
| `DRBX_CACHE_DIR` / `DRBX_DISABLE_COMPILATION_CACHE` | user cache dir / enabled | Points persistent XLA compilation cache to fast shared scratch on clusters (or disables it) |
| `DRBX_DISTRIBUTED=1` | off | Under `srun`/`mpirun` with several tasks, `drbx run` joins them through `jax.distributed` and the first task writes the outputs. Without it a step of N tasks runs N independent copies |
| `XLA_PYTHON_CLIENT_PREALLOCATE=false` | JAX preallocates | Lets several processes share a GPU |

One node, all of its GPUs:

```bash
srun -N 1 -n 1 --gpus-per-node=4 drbx run examples/inputs/hsx_fci_blob.toml
```

## Tokamak with an internal island chain

A `(2, 1)` resonance at the `q = 2` surface opens an island chain; the
four-field model evolves the density flux-driven (source shell in, wall buffer
out, nothing clamped). The traced islands match the pendulum width
`W = 4 sqrt(eps/(m |iota'|))` to about 1%, and in the turbulence-dominated
regime the mean profile flattens across the chain (gradient ratio 0.83). The
first figure shows the 3D state and the `q` profile
([movie](docs/media/island_tokamak_3d.gif)), the second the Poincare section,
and the third the final density, the evolving mean profile and the particle
balance (sheath and wall loss over source), which ends near 0.55: the run has
not reached a steady state. Production `48x96x32`
runs take about 1 h on one 16 GB GPU. Details in
[docs/island_tokamak.md](docs/island_tokamak.md).

<img src="docs/media/island_tokamak_3d.png" width="800" alt="Island-tokamak turbulence: 3D state, q profile and Poincare section">

<img src="docs/media/island_tokamak_poincare.png" width="700" alt="Poincare section of the island tokamak">

<img src="docs/media/island_tokamak_evolution.png" width="800" alt="Source-driven evolution of the island-tokamak profile">

```bash
python examples/island_tokamak_profiles.py   # the run (GPU recommended)
python examples/island_tokamak_figure.py     # figures and movie from its output
```

## Comparison with other edge and SOL codes

yes: supported; partial: partial or reduced; no: not supported; ?: not verified from a public source.
For DRBX, yes means the feature is on `main` and covered by tests.

| Feature | DRBX | BOUT++ / Hermes-3 | GRILLIX | GBS | SOLPS-ITER | EMC3-EIRENE | SOLEDGE3X |
|---|---|---|---|---|---|---|---|
| 3D turbulence | yes | yes [1b] | yes [3] | yes [5] | no [7] | no [8] | yes [9] |
| Stellarator / non-axisymmetric geometry | yes | partial [2] | partial [3] | yes [6] | no [7] | yes [8] | ? |
| FCI | yes | partial [2] | yes [3] | ? | no [7] | no [8] | ? |
| Open + closed field lines | yes | yes [1] | yes [3] | yes [5] | yes [7] | yes [8] | yes [9] |
| Fluid neutrals | partial [a] | yes [1] | yes [4] | ? | ? | no [8] | ? |
| Kinetic neutrals (EIRENE) | no | ? | ? | partial [5] | yes [7] | yes [8] | yes [9] |
| Sheath boundary conditions | partial [b] | yes [1] | yes [3] | yes [5] | yes [7] | yes [8] | yes [9] |
| Implicit time integration | partial [c] | yes [1] | yes [10] | ? | ? | ? | ? |
| GPU support | partial [d] | ? | no [10] | partial [5] | ? | ? | ? |
| Automatic differentiation / gradients | yes | ? | ? | ? | ? | ? | ? |
| Python / TOML interface | yes | partial [1] | ? | ? | ? | ? | ? |
| Open source | yes | yes [1] | ? | ? | ? | ? | ? |

<details>
<summary>Notes and evidence</summary>

DRBX notes:
- [a] Fluid neutral models (3D FCI: density, parallel velocity, temperature; 1D SOL: diffusive) with AMJUEL rates (`tests/test_native_recycling_sol.py`, `tests/test_fci_neutrals_3d.py`, `tests/test_neutral_energy_conservation.py`); no kinetic neutrals.
- [b] Bohm-type reduced sheath closures on targets and limiters (`tests/test_open_field_line_sol.py`).
- [c] Implicit Spitzer conduction in the 1D detachment model (`tests/test_native_detachment_sol.py`); the HSX backend uses IMEX steps with an implicit current-potential stage and implicit Spitzer-Harm conduction; the other 3D turbulence steps are explicit.
- [d] Runs on GPU through JAX and was measured by hand on an A4000; GPU is not exercised in CI.

Other codes (? means no public source was checked for that cell; it is not a claim that the feature is absent):
1. Hermes-3: Dudson et al., Comput. Phys. Commun. 296, 108991 (2024), [arXiv:2303.12131](https://arxiv.org/abs/2303.12131): CVODE, backward-Euler (PETSc) and IMEX-BDF2 time integration (sec. 2.1); fluid deuterium atoms coupled by reactions; Bohm–Chodura sheath boundaries; BOUT++ input files with Python post-processing; GPL-3 at [github.com/boutproject/hermes-3](https://github.com/boutproject/hermes-3). Kinetic neutrals, FCI and GPU are not discussed in that paper.
   1b. 3D turbulence: Dudson et al., TCV-X21 validation, [arXiv:2506.12180](https://arxiv.org/abs/2506.12180) (neutrals omitted there).
2. FCI and stellarator turbulence have been run in BOUT++ (BSTING: Shanahan, Dudson & Hill, PPCF 61, 025007 (2019), rotating ellipse and W7-X grids, no sheath boundaries in those runs); not established for Hermes-3 itself.
3. GRILLIX: Stegmeir et al., [GRILLIX: a 3D turbulence code based on the FCI approach](https://pure.mpg.de/rest/items/item_2537240_5/component/file_2570380/content), and [advanced divertor configurations](https://arxiv.org/abs/1908.05398); FCI is described as compatible with stellarator geometry, published applications are tokamaks.
4. GRILLIX fluid neutrals: [Self-consistent plasma-neutrals fluid modeling, PPCF (2025)](https://iopscience.iop.org/article/10.1088/1361-6587/add8ba).
5. GBS: Giacomin et al., J. Comput. Phys. (2022), [arXiv:2112.03573](https://arxiv.org/abs/2112.03573); self-consistent kinetic neutral model (GBS's own, not EIRENE); GPU port stated as planned.
6. GBS stellarators: [Global fluid simulation of plasma turbulence in stellarators with GBS, Nucl. Fusion (2024)](https://iopscience.iop.org/article/10.1088/1741-4326/ad4ef5); [TJ-K validation](https://arxiv.org/abs/2304.00758).
7. SOLPS-ITER: Wiesen et al., J. Nucl. Mater. 463, 480 (2015); [Bonnin et al., Plasma Fusion Res. 11, 1403102 (2016)](https://www.jstage.jst.go.jp/article/pfr/11/0/11_1403102/_article): B2.5 2D axisymmetric fluid transport coupled to EIRENE.
8. EMC3-EIRENE: [FusionWiki](https://wiki.fusion.ciemat.es/wiki/EMC3-EIRENE), [W7-X modelling, arXiv:2201.06341](https://arxiv.org/abs/2201.06341): 3D Monte Carlo fluid transport with anomalous diffusion and kinetic EIRENE neutrals; HSX application: Boeyaert et al., Nucl. Mater. Energy 42, 101874 (2025).
9. SOLEDGE3X: Bufferand et al., [Nucl. Fusion 61, 116052 (2021)](https://iopscience.iop.org/article/10.1088/1741-4326/ac2873): 2D transport or 3D turbulence, coupled to EIRENE, up to the first wall.
10. GRILLIX numerics: Zholobenko et al., Contrib. Plasma Phys. 59 (2019) with its 2020 corrigendum (semi-implicit time stepping with GMRES); Zholobenko, PhD thesis (TU München), GPU support listed as future work.

</details>

## Tests

```bash
pip install -e ".[dev]"   # or: pip install pytest pytest-xdist
pytest -n 2 -q -m "not slow"
pytest -n 2 -q -m "not slow" --cov=drbx --cov-branch   # with coverage
```

CI runs the fast suite on Python 3.10-3.12 (CPU). Policy:
[docs/testing_strategy.md](docs/testing_strategy.md).

## Documentation

- Physics and numerics: [physics_models.md](docs/physics_models.md),
  [equation_to_code_map.md](docs/equation_to_code_map.md),
  [code_structure.md](docs/code_structure.md).
- Performance and differentiability:
  [performance_and_differentiability.md](docs/performance_and_differentiability.md),
  [profiling_runtime.md](docs/profiling_runtime.md).
- Testing policy: [testing_strategy.md](docs/testing_strategy.md).
- Release notes: [release_notes.md](docs/release_notes.md).

## More

[Equation-to-code map](docs/equation_to_code_map.md),
[physics models](docs/physics_models.md),
[validation gallery](docs/validation_gallery.md) (with the comparison against
other edge codes), [island-tokamak write-up](docs/island_tokamak.md) and
[release notes](docs/release_notes.md).

## Citing and license

If you use DRBX in published work, please cite https://github.com/uwplasma/DRBX.
MIT license, see [LICENSE](LICENSE).
