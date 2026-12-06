# Validation Gallery

This page collects the current validation figures from the active validation
ladder. Figures embedded inline are committed compressed copies under
`docs/media/`. Full-resolution legacy campaign figures live on the
`validation-artifacts-2026-04-28` GitHub release; because this repository is
private, release-hosted images cannot render inline for readers, so those are
given as download links (they require repository access, or
`scripts/fetch_example_artifacts.py` to restore locally).

The figure classes match the main literature patterns used in verification
and edge/SOL validation papers: convergence curves and observed orders (Roy
2005, the GBS parallel-gradient work), profile and target comparisons
(TCV-X21, SOLPS-ITER), and differentiable-science summaries (JAX-Fluids and
related JAX solver papers).

## Figure Status

| Figure | Status | Meaning |
| --- | --- | --- |
| `Linear Dispersion / Linearized DRB` | `native_exact` | Drift-wave, shear-Alfven, interchange dispersion reproduced to machine precision. |
| `Hasegawa-Wakatani Turbulence` | `native_exact` | Linear growth matches the B2 eigenvalue; differentiable end to end. |
| `Fluid 1D MMS Convergence` | `native-validated` | Manufactured-solution observed orders on the promoted 1D fluid lane. |
| `Open SOL Two-Point Steady State` | `native-validated` | Mach 1 targets, half-upstream target density, roundoff-closed sheath accounting. |
| `Recycling / Detachment SOL` | `native-validated` | Neutral cushion, detachment onset, SD1D 13.6 eV scan reproduced (T_t 0.35%, flux 0.15%), implicit-derivative control. |
| `Rotating-Ellipse FCI` | `genuinely non-axisymmetric gate` | Autodiff metric; order-2 direct and traced parallel gradients; shape-differentiable. |
| `Stellarator Turbulence (closed/open)` | `native_operational` | 4-field interchange with limiter SOL drainage on the rotating ellipse. |
| `Stellarator FCI Validation` | `native non-axisymmetric gate` | Full-metric, field-line-map, operator, sheath/recycling, neutral, vorticity campaigns. |
| `VMEC-Extender Edge Field Import` | `self-contained synthetic imported-field gate` | Field-grid import, FCI maps, compact SOL smoke coupling on synthetic NetCDF fixtures. |
| `ESSOS / VMEX Imports` | `external geometry import gate` | Coil-field tracing, Poincare extraction, VMEC surface registration, traced-iota verification. |
| `Autodiff Diffusion Sensitivity / UQ / Inverse Design` | `differentiable validation` | Gradients vs finite differences, covariance pushforward vs Monte Carlo, gradient-based recovery. |
| `Strong Scaling` | `supporting performance audit` | Sharded FCI CPU scaling, single-GPU comparison, fixed-work diffusion scaling. |

## Linear Dispersion And Turbulence

![Linear dispersion benchmark](media/linear_dispersion.png)

![Linearized DRB survey](media/linear_drb_survey.png)

![Drift-wave turbulence](media/drift_wave_turbulence.gif)

Every analytic limit of the dispersion operators is reproduced to
1e-12–1e-16 in `tests/test_linear_dispersion.py`, and the nonlinear
Hasegawa-Wakatani model reproduces the B2 eigenvalue to machine precision
(`tests/test_hasegawa_wakatani.py`). Pages:
[Linear Dispersion Benchmark](linear_dispersion_benchmark.md),
[Drift-Wave Turbulence](drift_wave_turbulence.md).

## Fluid 1D MMS Convergence

![Fluid 1D MMS convergence](media/fluid_1d_mms_convergence.png)

An explicit manufactured-solution refinement bundle for the promoted 1D fluid
density, pressure, and momentum operators: per-resolution L2 errors and
observed orders on the same native lane used for the compact verification
tests. Details: [Fluid 1D MMS Convergence](fluid_1d_mms_convergence.md).

## Open SOL, Recycling, Detachment

![Open SOL flux tube](media/open_sol_flux_tube.png)

![Recycling SOL](media/recycling_sol.png)

![B6 SD1D scan](media/b6_detachment.png)

The 1D model is also compared with Hermes-3 on five grids at three operating points (grid-converged, pinned versions, swap tests of the sheath closure): [`benchmarks/hermes3_1d/README.md`](../benchmarks/hermes3_1d/README.md). The remaining difference is +3.4% in `n_up` and +5% in `T_t` at equal recycled-neutral energy and is not yet attributed to a process.

![Detachment control](media/detachment_control.png)

The open-slab two-point steady state, the coupled recycling SOL with the
hermes-3 AMJUEL reactions, the SD1D-matched 13.6 eV scan, and gradient-based
target-temperature control. Gates: `tests/test_open_field_line_sol.py`,
`tests/test_native_recycling_sol.py`, `tests/test_native_detachment_sol.py`,
`tests/test_detachment_control.py`. Pages:
[Open-Field-Line SOL](open_field_line_sol.md),
[Neutrals and Recycling](neutrals_recycling.md).

## Rotating-Ellipse FCI

![Rotating-ellipse FCI](media/rotating_ellipse_fci.png)

The classical rotating-ellipse (`l = 2`) stellarator, the canonical minimal
non-axisymmetric field. Its metric is built by automatic differentiation of
the analytic embedding (exact, and differentiable with respect to the shape),
and the FCI parallel gradient converges at second order for both the direct
and the traced-field-line operator. Gate:
`tests/test_rotating_ellipse_fci.py`; page:
[Rotating-Ellipse FCI](rotating_ellipse_fci.md). Regenerate:

```bash
PYTHONPATH=src python examples/stellarator/rotating_ellipse_fci.py
```

## Stellarator Turbulence And Geometry

![Stellarator turbulence summary](media/stellarator_turbulence_summary.png)

![Island divertor](media/island_divertor.png)

![Stellarator FCI geometry campaign](media/stellarator_fci_geometry_campaign.png)

![Stellarator SOL showcase poster](media/stellarator_sol_showcase_poster.png)

The 4-field closed-vs-limiter-open comparison
(`examples/stellarator/stellarator_turbulence.py`), the island-divertor
stochastic SOL, and the synthetic stellarator FCI validation campaign
(geometry/metric checks with inverse residual ~1.44e-14, operator MMS
convergence with observed orders ~1.9, sheath/recycling and neutral balances
closed to roundoff, metric-weighted vorticity inversion to ~1.3e-3). The
campaign numbers and per-campaign figures are documented in
[Stellarator FCI Validation](stellarator_fci_validation.md).

## Imported Geometry (ESSOS, VMEC, VMEX)

![ESSOS Landreman-Paul QA field-line import](media/essos_landreman_paul_qa_fieldline_import.png)

![Closed vs open vacuum Poincare](media/closed_open_vacuum_poincare.png)

![Stellarator 3D field lines](media/stellarator_3d_field_lines.png)

ESSOS-owned field evaluation, adaptive field-line tracing, and Poincare
extraction exported into portable artifacts; VMEC surface registration; the
VMEX adapter with traced rotational transform matching the wout `iotaf`
profile to ~1e-6. Pages: [ESSOS Coil Fields](essos_fieldline_import.md),
[VMEC Extender Edge Fields](vmec_extender_edge_fields.md).

## Differentiable Validation

![Autodiff sensitivity](media/autodiff_sensitivity.png)

![Autodiff uncertainty](media/autodiff_uncertainty.png)

![Autodiff inverse design](media/autodiff_inverse_design.png)

- `jax.grad` sensitivities match centered finite differences on all promoted
  design parameters;
- first-order covariance pushforward agrees with vectorized Monte Carlo on
  scalar and field quantities of interest;
- the inverse-design loop reduces the objective from about `2.95e-3` to about
  `5.52e-5`.

Details and commands: [Autodiff And Scaling Examples](autodiff_and_scaling_examples.md).

## Performance Evidence

![Turbulence performance](media/performance.png)

![Differentiation methods](media/differentiation_methods.png)

![Strong scaling](media/strong_scaling.png)

![Fixed-work diffusion scaling](media/strong_scaling_diffusion.png)

Measured turbulence throughput, gradient-method costs, sharded FCI strong
scaling (7.4x at 16 CPU shards; ~96x on one A4000 vs one CPU shard), and the
fixed-work diffusion scaling audit. Context and caveats:
[Performance And Differentiability](performance_and_differentiability.md).

## Legacy Campaign Artifacts (release-hosted)

Earlier campaign bundles remain on the `validation-artifacts-2026-04-28`
release for maintainers: the diffusion/vorticity short-window parity figures,
the restartable-diffusion demo panels, the diverted-tokamak and TCV-X21
movie packages (their regeneration example scripts have since been removed;
the builder module `src/drbx/validation/diverted_tokamak_movie.py` is
still tested), the per-campaign stellarator FCI figure set, and the ESSOS
imported DRB movie QA bundles. Restore locally with:

```bash
python scripts/fetch_example_artifacts.py
```

Asset names for the per-campaign figures are listed in
[Stellarator FCI Validation](stellarator_fci_validation.md).

## Comparison with other edge and SOL codes

Partial indicates reduced support. Unverified means the public sources do not establish support.
For DRBX, Yes means the feature is on `main` and covered by tests.

| Feature | DRBX | BOUT++ / Hermes-3 | GRILLIX | GBS | SOLPS-ITER | EMC3-EIRENE | SOLEDGE3X |
|---|---|---|---|---|---|---|---|
| 3D turbulence | Yes | Yes [1b] | Yes [3] | Yes [5] | No [7] | No [8] | Yes [9] |
| Stellarator / non-axisymmetric geometry | Yes | Partial [2] | Partial [3] | Yes [6] | No [7] | Yes [8] | Unverified |
| FCI | Yes | Partial [2] | Yes [3] | Unverified | No [7] | No [8] | Unverified |
| Open + closed field lines | Yes | Yes [1] | Yes [3] | Yes [5] | Yes [7] | Yes [8] | Yes [9] |
| Fluid neutrals | Partial [a] | Yes [1] | Yes [4] | Unverified | Unverified | No [8] | Unverified |
| Kinetic neutrals (EIRENE) | No | Unverified | Unverified | Partial [5] | Yes [7] | Yes [8] | Yes [9] |
| Sheath boundary conditions | Partial [b] | Yes [1] | Yes [3] | Yes [5] | Yes [7] | Yes [8] | Yes [9] |
| Implicit time integration | Partial [c] | Yes [1] | Yes [10] | Unverified | Unverified | Unverified | Unverified |
| GPU support | Partial [d] | Unverified | No [10] | Partial [5] | Unverified | Unverified | Unverified |
| Automatic differentiation / gradients | Yes | Unverified | Unverified | Unverified | Unverified | Unverified | Unverified |
| Python / TOML interface | Yes | Partial [1] | Unverified | Unverified | Unverified | Unverified | Unverified |
| Open source | Yes | Yes [1] | Unverified | Unverified | Unverified | Unverified | Unverified |

<details>
<summary>Notes and evidence</summary>

DRBX notes:
- [a] Fluid neutral models (3D FCI: density, parallel velocity, temperature; 1D SOL: diffusive) with AMJUEL rates (`tests/test_native_recycling_sol.py`, `tests/test_fci_neutrals_3d.py`, `tests/test_neutral_energy_conservation.py`); no kinetic neutrals.
- [b] Bohm-type reduced sheath closures on targets and limiters (`tests/test_open_field_line_sol.py`).
- [c] Implicit Spitzer conduction in the 1D detachment model (`tests/test_native_detachment_sol.py`); the 3D turbulence steps are explicit.
- [d] Runs on GPU through JAX and was measured by hand on an A4000; GPU is not exercised in CI.

Other codes (Unverified means no public source was checked for that cell; it is not a claim that the feature is absent):
1. Hermes-3: Dudson et al., Comput. Phys. Commun. 296, 108991 (2024), [arXiv:2303.12131](https://arxiv.org/abs/2303.12131): CVODE, backward-Euler (PETSc) and IMEX-BDF2 time integration (sec. 2.1); fluid deuterium atoms coupled by reactions; Bohm–Chodura sheath boundaries; BOUT++ input files with Python post-processing; GPL-3 at [github.com/boutproject/hermes-3](https://github.com/boutproject/hermes-3). Kinetic neutrals, FCI and GPU are not discussed in that paper.
   1b. 3D turbulence: Dudson et al., TCV-X21 validation, [arXiv:2506.12180](https://arxiv.org/abs/2506.12180) (neutrals omitted there).
2. FCI and stellarator turbulence have been run in BOUT++ (BSTING: Shanahan, Dudson & Hill, PPCF 61, 025007 (2019), rotating ellipse and W7-X grids, no sheath boundaries in those runs); not established for Hermes-3 itself.
3. GRILLIX: Stegmeir et al., [GRILLIX: a 3D turbulence code based on the FCI approach](https://pure.mpg.de/rest/items/item_2537240_5/component/file_2570380/content), and [advanced divertor configurations](https://arxiv.org/abs/1908.05398); FCI is described as compatible with stellarator geometry, published applications are tokamaks.
4. GRILLIX fluid neutrals: [Self-consistent plasma-neutrals fluid modeling, PPCF (2025)](https://iopscience.iop.org/article/10.1088/1361-6587/add8ba).
5. GBS: Giacomin et al., J. Comput. Phys. (2022), [arXiv:2112.03573](https://arxiv.org/abs/2112.03573); self-consistent kinetic neutral model (GBS's own, not EIRENE); GPU port stated as planned.
6. GBS stellarators: [Global fluid simulation of plasma turbulence in stellarators with GBS, Nucl. Fusion (2024)](https://iopscience.iop.org/article/10.1088/1741-4326/ad4ef5); [TJ-K validation](https://arxiv.org/abs/2304.00758).
7. SOLPS-ITER: Wiesen et al., J. Nucl. Mater. 463, 480 (2015); [Bonnin et al., Plasma Fusion Res. 11, 1403102 (2016)](https://www.jstage.jst.go.jp/article/pfr/11/0/11_1403102/_article): B2.5 2D axisymmetric fluid transport coupled to EIRENE.
8. EMC3-EIRENE: [FusionWiki](https://wiki.fusion.ciemat.es/wiki/EMC3-EIRENE), [W7-X modelling, arXiv:2201.06341](https://arxiv.org/abs/2201.06341): 3D Monte Carlo fluid transport with anomalous diffusion and kinetic EIRENE neutrals; HSX application: Boeyaert et al., Nucl. Mater. Energy 42, 101874 (2025).
10. GRILLIX numerics: Zholobenko et al., Contrib. Plasma Phys. 59 (2019) with its 2020 corrigendum (semi-implicit time stepping with GMRES); Zholobenko, PhD thesis (TU München), GPU support listed as future work.
9. SOLEDGE3X: Bufferand et al., [Nucl. Fusion 61, 116052 (2021)](https://iopscience.iop.org/article/10.1088/1741-4326/ac2873): 2D transport or 3D turbulence, coupled to EIRENE, up to the first wall.

</details>

## Regeneration

The current inline gallery is regenerated entirely by committed example
scripts (`examples/tokamak/`, `examples/sol/`, `examples/stellarator/`,
`examples/benchmarks/`, `examples/autodiff/`) plus
`scripts/run_fluid_1d_mms_convergence.py`, no external inputs required.
The imported-geometry figures also need the ESSOS or VMEX
checkout named on their pages.
