# FCI nodal manufactured solutions

`drbx.fci_nodal` builds and evolves electromagnetic drift-reduced Braginskii
manufactured solutions (MMS) on an HSX vessel. The perpendicular operators
and parallel flux-box operators use one Zernike core-ring layout. The geometry
build traces field lines and constructs a polygon representation of the wall.
One wall-band closure supplies the parallel boundary terms for the conducting
wall (conducting_wall) and the floating wall (floating_wall).

At each stage of explicit third-order SSP Runge–Kutta (SSPRK3), the backend
solves for the electrostatic potential by polarization and for the parallel
vector potential by Ampère's law with electron inertia. The manufactured
configuration runs on CPU in float64, uses algebraic flux correction (AFC),
and has magnetic flutter off. [Running FCI nodal cases](fci_nodal_running.md)
gives the commands, a minimal deck, build and step costs, and batch scripts.

## Model

The equations are read from `drb/owner_operator.py`,
`operators/parallel/linear_ops.py` and `drb/walls.py`. Term by term they are the
Boussinesq drift-reduced Braginskii set of GBS (Giacomin et al., J. Comput.
Phys. 463, 111294, 2022), with \(1/B\) in the curvature operator. The evolved state is \(n, T_e, T_i, V_{\parallel i}, w, \omega\) with
\(w = V_{\parallel e} - \mu A_\parallel\). Every right-hand-side evaluation
first solves

$$
\rho_*^2 \nabla_\perp^2 \psi = \omega,\qquad \phi = \psi - \tau n T_i,\qquad
\left(-\nabla_\perp^2 + \hat\beta \mu n\right) A_\parallel = \hat\beta n (V_{\parallel i} - w),
$$

and sets \(j = -\nabla_\perp^2 A_\parallel/\hat\beta\),
\(V_{\parallel e} = V_{\parallel i} - j/n\), \(p_e = nT_e\), \(p_i = nT_i\). Then

$$
\begin{aligned}
\partial_t n &= -\rho_*[\phi,n] + 2\rho_*\big(\mathcal C(p_e) - n\,\mathcal C(\phi)\big) - \nabla_\parallel\!\cdot(nV_{\parallel e}),\\
\partial_t T_e &= -\rho_*[\phi,T_e] + \tfrac{4\rho_*}{3}\big(\tfrac72 T_e\mathcal C(T_e) + \tfrac{T_e^2}{n}\mathcal C(n) - T_e\mathcal C(\phi)\big)
 - V_{\parallel e}\nabla_\parallel T_e + \tfrac{2T_e}{3n}\big(0.71\,\nabla_\parallel\!\cdot j - n\nabla_\parallel\!\cdot V_{\parallel e}\big) + \tfrac{2\nu}{3n} j^2,\\
\partial_t T_i &= -\rho_*[\phi,T_i] + \tfrac{4\rho_*}{3}\big(T_i\mathcal C(T_e) + \tfrac{T_eT_i}{n}\mathcal C(n) - T_i\mathcal C(\phi)\big) - \tfrac{10}{3}\rho_*\tau T_i\mathcal C(T_i)
 - V_{\parallel i}\nabla_\parallel T_i + \tfrac{2T_i}{3n}\big(\nabla_\parallel\!\cdot j - n\nabla_\parallel\!\cdot V_{\parallel i}\big),\\
\partial_t V_{\parallel i} &= -\rho_*[\phi,V_{\parallel i}] - V_{\parallel i}\nabla_\parallel V_{\parallel i} - \nabla_\parallel(p_e + \tau p_i)/n,\\
\partial_t w &= -\rho_*[\phi,V_{\parallel e}] - V_{\parallel e}\nabla_\parallel V_{\parallel e} - \mu\nabla_\parallel p_e/n - 0.71\mu\nabla_\parallel T_e + \mu\nabla_\parallel\phi + \mu\nu j,\\
\partial_t \omega &= -\rho_*[\phi,\omega] + \tfrac{2\rho_* B^2}{n}\mathcal C(p_e + \tau p_i) - V_{\parallel i}\nabla_\parallel\omega + \tfrac{B^2}{n}\nabla_\parallel\!\cdot j,
\end{aligned}
$$

plus \(\chi_f\nabla_\parallel^2 f + D_f\nabla_\perp^2 f\) on every field \(f\) and,
in a manufactured run, the source \(S = \partial_t U^* - \mathrm{RHS}(U^*)\)
evaluated from the continuum (`mms/evolved.py`). Parallel advection is in
split form with characteristic upwind face dissipation (`owner_runtime.py`).

| Symbol | Discretisation |
| --- | --- |
| Parallel transport gradient and divergence | With weak gradient \(S\), surface trace \(T\) and signed surface measure \(W\), the gradient is \(H_p^{-1}S p\) and the divergence is \(H_p^{-1}(T^T W f_w-S^T f)\). Here \(f_w\) is the flux supplied by the wall closure. |
| \([\phi,f]\) | split-form SBP E×B advection of \((\mathbf h\times\nabla\phi)\cdot\nabla f/\lvert J\rvert\) (`operators/perp/sbp_bracket.py`) |
| \(\mathcal C(f)\) | SBP derivative along the curvature flux \(\lvert J\rvert\mathbf K/B\) (`operators/perp/sbp_curvature.py`) |
| \(\nabla_\perp^2\) | nodal SBP Laplacian on the Zernike core-ring planes, nodal mass \(H_p\) |

**Normalisation.** \(n\) in \(n_0\), temperatures in \(T_{e0}\), velocities in
\(c_{s0}\), \(\phi\) in \(T_{e0}/e\), \(B\) in the reference field,
\(\rho_* = \rho_{s0}/L = 4.5\times10^{-4}\), and time in \(L/c_{s0}\) as the unit
coefficient of parallel advection implies; the code does not record \(L\).

**Fixed parameters** (`drb/owner_load.py`; \(\chi\) and \(D\) are repeated in
`case/_wall_data.py`). `RuntimeOptions` refuses anything else with
`Supported model parameters require tau=1 and mu=1836`.

| \(\tau\) | \(\mu\) | \(\nu\) | \(\hat\beta\) | \(\chi\): \(n, T_e, T_i, V_{\parallel i}, V_{\parallel e}, \omega\) | \(D\): \(n, T_e, T_i, V_{\parallel i}, V_{\parallel e}, \omega\) |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 1836 | 0.0027 | 19.29 | 0.01, 400, 11, 5.6, 180, 0.06 | (1, 1.2, 1.4, 0, 0, 0.8) × 10⁻⁵ |

**Absent from the model:** electron–ion energy exchange; temperature-dependent
resistivity (\(\nu\) is constant) and parallel conduction (\(\chi\) is constant,
no flux limiter); ion gyroviscosity and parallel viscosity; neutrals;
magnetic flutter (`owner_actions` raises unless `flutter = 'off'`);
\(0.71\,j\nabla_\parallel T_e/n\) in the heat flux (also absent in GBS).
\(\chi_n\) and \(\chi_\omega\) are numerical diffusion.

**Walls.** With `floating_wall`, the parallel targets impose Bohm outflow
\(V_{\parallel i} = \sigma\max(\sigma V_{\parallel i}, c_s)\), \(c_s = \sqrt{T_e + \tau T_i}\),
\(\sigma\) the outward field-line sign, \(V_{\parallel e} = V_{\parallel i}\) apart
from the manufactured residual current, and the wall potential
\(\phi = \Lambda T_e\) with \(\Lambda = \tfrac12\ln[\mu/(2\pi(1 + \tau T_i/T_e))]\),
as in the magnetic-presheath conditions of Loizu et al., Phys. Plasmas 19,
122307 (2012), without heat transmission or secondary emission.
`conducting_wall` is a manufactured closure linearised about
\(n = T_e = T_i = 1\), with its wall matrix built at \(\tau = 1\)
(`case/_wall_data.py`); it is not a sheath model.

**Time step.** SSPRK3 (Shu–Osher) uses 0.9 times the smaller of the scalar
positivity bound and the parallel velocity diffusion bound, multiplied by
`mms.dt_scale` (default 1). The scalar bound is
\(\min_{f\in\{n,T_e,T_i\}}\min_i H_{p,i}/(\chi_f d_{f,i})\), with the
field-specific low-order diffusion diagonal \(d_{f,i}\). The velocity bound is
\(\min_{f\in\{V_i,V_e\}} 2/(\chi_f\max_i\sum_j |K_{D,ij}|/m_i)\), with Dirichlet
stiffness \(K_D\) and mass \(m_i\) (`drb/owner_operator.py`, `owner_timestep`).
The last step to each target is shortened as needed. There is no advective, E×B,
curvature, electron-wave or Alfvén limit. The MMS targets are \(t = 6.906\times10^{-4}\) and \(t = 5\times10^{-3}\).

## Device inputs and symmetry

Supply a MAKEGRID field archive, its coil currents in archive order, and the
vessel file. The build uses a fixed spline fit and exact level-set planes.
It derives one filtered field table from the device inputs and uses it
throughout the case.

| `fci_nodal.symmetry` | Build region |
| --- | --- |
| `nfp` | Build source geometry for one field period and replicate it around the torus. The number of eta planes must be divisible by `field_periods`. |
| `none` | Build source geometry over the full turn without period replication. `field_periods` still describes the device and field filter. |

## Build and run a case

Use a TOML deck with `[model] backend = "fci_nodal"`. The
[Deck Reference](decks.md#nodal-fci-manufactured-cases) lists all keys.

| Deck table | Settings |
| --- | --- |
| `[fci_nodal]` | `case_dir` holds build and run products. `resolution` sets the perpendicular resolution. The full-turn plane count `eta_planes` defaults to `resolution`. `symmetry` and `field_periods` set the geometry layout. `owners` sets the number of owner slabs and defaults to one. `threads` is a positive integer and defaults to two. |
| `[geometry]` | Device paths and currents, polygon `rings` and `polygon_trace_substeps`, dense metric `resolution`, fixed map and fit settings. |
| `[field_filter]` | `max_harmonic_per_period`, `samples_per_period` and `table_grid` set the shared field table. |
| `[physics]`, `[physical]` | `[physical]` replaces the manufactured run with a seeded initial-value run; `[physics]` sets its coefficients. See [Physical runs](#physical-runs). |
| `[mms]` | `wall_law` selects `conducting_wall` or `floating_wall`. `field_profile` selects `wall_flat_temperature` or `prescribed_wall_heat_flux`. `max_steps` caps the advance. `dt_scale = 0.5` halves the nominal timestep. `capture_static_rhs` records the RHS on the exact solution at the first milestone. The owner launch and device settings select how the advance runs. |

Set the MAKEGRID and vessel paths in `examples/inputs/fci_nodal_mms.toml`.
The example uses the shipped vessel and an external MAKEGRID archive.
Its reference-field normalization grid is `[16, 16, 16]`. The fit sample grid and
metric mesh are fixed at `[8, 9, 8]` and `[64, 64, 64]`. Relative paths
resolve from the deck file. Override a setting with `--set table.key=value`.

Set `geometry.polygon_trace_substeps` to change the dense polygon tracer's RK4
substeps per plane hop. The default is 16. Indexed midpoint geometry uses
its own 64-substep full-hop step size. Use a separate case directory when
changing the polygon substep count so the build starts a matching ray journal.

The dense tracer selects its batch size from the number of uncached rays and
the local build device count. It uses up to 64 rays per device by default,
with smaller batches for short calls or tight memory budgets. The estimate
includes the number of RK4 substeps. Set `geometry.polygon_trace_batch_size`
to a positive integer to choose a different per-device cap. The cap can be
changed when resuming an existing ray journal.

```bash
drbx inspect examples/inputs/fci_nodal_mms.toml
drbx build examples/inputs/fci_nodal_mms.toml
drbx build examples/inputs/fci_nodal_mms.toml --verify-only
drbx run examples/inputs/fci_nodal_mms.toml
```

The build writes one operator file, `case_dir/case.nc`. The previous publication
stays readable until the replacement has closed successfully. The normal loader
checks the manifest and the arrays it reads. `build --verify-only` checks the
deck settings and every array checksum. The case ID binds the scientific
settings, device-input digests and stored operator contents.

In Python, `build_case(options, case_dir)` returns the published NetCDF path.
`run_mms(case_dir, mms_options, build_options=options)` uses that file and
regenerates the requested manufactured profile from the original device inputs
and fitted field checkpoint. It returns the owner state directory and summary fields.

Set `[field_filter].filter_map = true` only for filtered verification
geometry. It keeps the field filter’s eta harmonics in the solved map’s
R, Z and phi−eta channels and fits a Fourier–Zernike map to the result.
In the resolution 16 HSX check, the raw field and plane normal had a
tangent of their angle of about 0.03 RMS, rising to about 0.08 at the
edge. The u = 1 surface followed the vessel to about 2 mm RMS.

## Build products

One coordinating process retains the fitted field, polygon, indexed geometry and
operator assembly in memory.

| Location | Contents |
| --- | --- |
| `tracing/` | Committed dense ray batches and their ordered ledger |
| `case.nc:/case` | Scientific settings, input digests and operator descriptors |
| `case.nc:/grid` | Resolution, symmetry, period count `nfp` and owner plane boundaries |
| `case.nc:/shared` | Model parameters, reference magnetic field and perpendicular penalties |
| `owners/<id>/layout` | Record and wall-hit ownership |
| `owners/<id>/parallel/{nodal,faces,wall_hits,mass_solve}` | Sparse weak forms, face quadrature, interpolation, wall observations, merged hit coordinates, launch node IDs and local mass factors |
| `owners/<id>/endpoint` | Weak mapped gradient, surface trace, wall traction and heat transfer, quadrature weights and electron heat stiffness |
| `owners/<id>/{perpendicular,mass,wall,limiter,electron_limiter}` | Metric and SBP coefficients, parallel mass, boundary maps and flux-correction connectivity |

The runtime reconstructs nodal coordinates and reference quadrature weights from the layout.
The paired parallel gradient and divergence use the perpendicular mass and the
same weak gradient and wall trace. Wall fluxes use a 4 × 4 surface rule per
angular cell. Electron heat diffusion includes the traced cut-segment energy
and its prescribed surface load. Algebraic flux correction uses the stiffness
of each scalar. The v4 case stores the wall geometry needed for MMS. Rebuild older
`case.nc` files with `drbx build`. Matching v3 tracing checkpoints can be
reused. For earlier trace formats, start in a new case directory.
Each owner also stores its rows of the nodal transposes `CT` and `BT`.
The Dirichlet stiffness includes the wall contribution. The velocity update
combines the prescribed wall load and stiffness action before dividing by
the perpendicular mass.
MMS restores the fitted continuous field from the header of `tracing/calls.journal`.
Each rank reads `points` (three logical coordinates) and `launch_nodes` (global
node indices) for its owners in the same order as the wall trace rows.
The manufactured field and wall fluxes are evaluated for the selected profile.
MMS does not read ray frames or reassemble polygons.

Polygon construction keeps its meshes, quadrature, wall rows and repaired
geometry in the build process. Dense ray checkpoints live in the case's
`tracing/` directory. Each source plane appends its batches to one indexed
`.gds` file per tracing phase. The header of `calls.journal` stores the fitted
metric, sampled field table, interpolation coefficients and magnetic-field
normalization once. Its SHA-256 digest binds this fit to `case.nc`. After
flushing a complete call, the controller appends its seed keys, byte ranges
and checksums. A restart restores the same fitted field, recomputes the
polygons and replays the committed rays in their original order. The build
checks the original inputs and fit identity before resuming.

Before wall refinement, the builder selects in-scope cell sides with more than
1% unresolved flux and no positive plane-seeded wall flux. It replaces those
wall rows and refreshes retained rows when a refinement ray resolves their
barycentre lookup. Base polygon diagnostics run once on the updated geometry.

For plane-seeded wall flux, each plane integrates contiguous blocks of up to
24 triangles per device with order-8 quadrature. The owner evaluates the field
on the ray mesh and collects the fluxes in triangle order. Refinement integrates
the fans for replacement rows and retained rows with newly resolved barycentres.

`mms_errors.json` gives common-Hp RMS and maximum node errors against the exact
solution by field and region at each reached target. It records the first step
wall time and the mean over subsequent steps, excluding target diagnostics.

During an advance, each stage uses the previous stage's vector potential and
polarization solution as initial guesses. The first stage starts from zero.
The solver uses a guess only if it reduces the initial residual and keeps
the convergence tolerance relative to the current right hand side. A root
retry uses the same inputs as the first attempt.

The plane preconditioners eliminate ring blocks from the wall toward
the core. This keeps the core coupling local. A single owner stores only
the suffix of blocks needed by any plane, dropping exact zeros. Multiple
owners pad the coupling to a common size. The conjugate gradient loop
tests the residual before applying the preconditioner, including when
the initial guess already meets the tolerance.

Polarization applies the SBP energy form directly to both the current wall
lift and the projected field. The strong wall condition still fixes the
trace. Perpendicular diffusion applies the same matrix-free conormal energy
to the physical fields with nonzero \(D_f\). The owner actions select these
fields once at setup. The manufactured coefficients select density, both
temperatures and vorticity. When differentiating with respect to \(D\),
construct the actions with the traced coefficients so all six fields
contribute to derivatives even at zero. The wall flux and the inverse
nodal mass enter separately. Cases store the SBP coefficients and trace maps
without assembling a global perpendicular stiffness matrix.

Local single-owner MMS runs checkpoint accepted states at targets and every
600 seconds by default. In `[mms]`, `checkpoint_interval_seconds` changes that
interval. `segment_steps` and `segment_wall_seconds` limit an invocation while
`max_steps` remains the total limit. On exit status 3, repeat the same deck to
resume. Each checkpoint includes the last stage's two potentials so the
next solve starts with the same guesses after a restart. The published
nodal state still contains six fields. The segment controls are available
for local single-owner runs.

The parallel operator uses the absolute-flux action and its analytic derivative in
`operators/parallel/absolute_flux.py`. Wall preparation evaluates the magnetic
field direction through `evaluators/magnetic_field.py`, also used for
metric differentiation in geometry and parallel construction. Both endpoint
construction and MMS use the fitted field's geometric divergence
\(\nabla\cdot\mathbf b=(\nabla\cdot\mathbf B)/|\mathbf B|-\mathbf b\cdot\nabla\log|\mathbf B|\).
The MMS sources retain the fitted field's residual divergence in transport
\(\nabla\cdot(\mathbf b F)\) and diffusion
\(\nabla\cdot[\mathbf b(\mathbf b\cdot\nabla f)]\).

Face matrix projection and nonlinear face records share a packed interface when
it fits the build memory budget. Projection groups by the two nodal owners.
Nonlinear records also distinguish the toroidal interface and geometry source.

The single build owner creates one local CPU mesh for all stages.
`fci_nodal.build_devices` sets its size and defaults to one. The owner advances
source planes in canonical order. Checkpoint call and frame boundaries are
independent of the device count. `fci_nodal.threads` controls native numerical
library threads. The build defaults to 80% of the available host or job memory. Set
`fci_nodal.memory_budget_bytes` for an explicit cap. MMS execution uses the
owner count independently.

## Owner-sharded builds and MMS

The build uses one process and a local CPU mesh. The number of build
devices controls how work is distributed within that process. JAX kernels
operate on batches with a limited set of capacities. For irregular polygon
fragments and sparse rows, the builder packs live entries from local CPU
buffers in canonical order. This avoids compiling a separate slice for each
output length. Extra rows in dense wall solves form an uncoupled identity
block. The exported operators contain only the physical rows.

An owner holds a contiguous slab of whole toroidal (eta) planes. The perpendicular and parallel operators
use the same slab boundaries and canonical nodal order. Each owner must
hold at least four planes. For example, at resolution 16 with two owners, the slabs
have eight planes each.

Omit `owners` for one slab, or set it in `[fci_nodal]` to split the full
layout into several slabs, including at resolution 32 and above. Use a separate
case directory when changing the owner count.

Each rank reads its addressable operator sections and shared layout metadata.
The run writes `node_ids.npy` and `nodal_state.npy` under its owner directories
in `mms_run/`. With `mms.capture_static_rhs` enabled, each owner also writes
`static_rhs.npz`. Each run has a shared `result.json` with scalar summaries.
Single-owner checkpoints bind the state to the case ID, run settings,
precision and JAX version.

`mms/evolved.py` assembles manufactured stages in `owner_stage` and
constructs the conducting_wall and floating_wall wall data. `mms/cache.py` validates and places
prepared manufactured_field_data rows on the owner layout. The conducting_wall and floating_wall closures are
created from the residual and exterior state for each stage.

Set `mms.face_record_chunk` to a positive integer to control the number of face
records evaluated in each scan step of the advance. CPU decks default to
131,072 records. Programmatic CPU runs without an override use 16,384.
GPU runs use 65,536 for shards with at least that many records and 16,384
otherwise. The override is part of the run and
checkpoint identity. With local launch and one owner, the advance runs on
the first GPU that JAX finds (`mms.device = "auto"`, the default) and on CPU
otherwise. Set `mms.device = "gpu"` to advance with local launch on the first
visible GPUs, one per owner, or set `mms.device = "cpu"` to use CPU. Build,
wall data and preparation run on CPU. GPU results agree with CPU results to
round-off, with last-bit differences expected. Supply a GPU-enabled JAX
installation matching the installed JAX version. DRBX does not install it.

On one GPU, the loader precomputes two small Fourier differentiation
matrices for rings of up to 128 nodes. Both the scalar Ampère and polarization
operators apply the nodal and half-node derivatives. For even rings the nodal
derivative drops the Nyquist mode and the half-node derivative retains its
cosine contribution. At 48 nodes the matrices use 36 KiB in FP64. Larger rings,
multifield products, CPU runs and multiple owners keep the FFT implementation.
For single-GPU MMS workers with jaxlib 0.12 or later, the launcher enables
XLA command buffers for eligible loops unless the caller has already set
`--xla_gpu_enable_command_buffer`. This lets the GPU test convergence on
each iteration with the same residual tolerances and iteration limits.

On a single GPU, the case loader groups faces that interpolate from the same
nodes. One batch applies up to 32 sets of interpolation weights to the gathered
nodal fields. Flux deposition uses the transpose of those same weights. Cases
with little stencil reuse and runs with multiple owners use the sparse matrices.

For a single GPU with disjoint wall mass blocks, the loader also combines
the linear wall trace, signed lift and mass solve once per plane. It stores
these blocks and the active coupling rows in device memory for both the
forward and transpose actions. The floating wall also needs the ion
velocity gradient. For well-conditioned FP64 blocks, the loader solves
against the identity once and reuses the result on the changing ion data.
If the estimated condition bound times machine epsilon reaches 1e-13 on
any plane, all planes retain the factored solve. The derivative rule uses the
factored solve for the value and tangent to preserve the branch choice at
the sound speed. Conducting walls skip this extra allocation. These
optimizations add no arrays to the case file. Where wall stencils repeat,
the floating wall interpolates four fields and the solved ion gradient
together and uses the same weights for velocity deposition.

On a single GPU, unpadded sparse products with canonical columns and no
halo use direct CSR multiplication. The velocity and electron heat products
reuse the common parallel stiffness action and apply sparse differences
computed at load time. No small entries are dropped by tolerance. Timestep
bounds and limiter neighborhoods still use the full operators.

On a single GPU, the limiter groups rows by the number of intervals needed
to cover each neighborhood. It reduces the minima and maxima of each field
independently and restores nodal order. Differentiation uses the original
sparse neighbors to preserve the derivative convention at ties.

For single-GPU scalar diffusion, the loader matches limiter edges by both
node IDs and the exact stiffness coefficient. When matches account for at least
half the combined set of shared and exceptional entries, the three fields
traverse matching edges together.
Edges with different weights or endpoints are handled separately. Each
field keeps its own extrema, budgets and limiting factor. The same limited
flux is returned with opposite signs at the two endpoints.

On a flat profile with sharp jumps, GPU summation order can move a limiter
ratio onto or off a clipping threshold. The limited flux can agree to
roundoff while its derivative changes.
Check sensitivities near these thresholds before relying on them.

The loader combines fixed geometric factors for face jumps and deposition.
The wall preparation step lifts prescribed scalar fluxes into nodal rates.
For evolving MMS data the base lift is scaled by the stage amplitude.
State-dependent boundary fluxes and limiter ratios are evaluated at each
stage.

On every device, each right-hand-side evaluation starts with the analytic
parallel characteristic roots, with the bracketed recovery branch omitted. If
any face or wall record needs recovery, the worker repeats that evaluation
with the full program and uses its result.

The compiled RHS combines the root recovery flag, face validity and solver
convergence into one decision. On success the worker reads just that decision
before accepting the new potential guesses. Each SSPRK3 stage then combines
the state update, strong wall projection and validity reduction in one compiled
call. The worker checks for finite values and positive density and temperatures
after projection and before continuing. MMS keeps the
accepted solver histories on the device for up to 32 timesteps and transfers
them in batches, including any partial batch before a checkpoint or final
report. Each stage still has its own entry in the saved history.

With `mms.launch_mode = "local"` (default), a single process uses one JAX
device per owner on the selected platform. With `"per_owner"`, the advance
uses one process and one CPU device per owner, coordinated over loopback on
one machine. With
`"scheduler"`, the driver appends a rank entry to `mms.rank_command`
and invokes it once. Supply the command and its arguments as a TOML list.
The command must start exactly one task per owner, pass the appended command
to every task, supply a unique zero-based task index, and wait for the team.
By default the launcher reads the index from `SLURM_PROCID`. Set
`mms.rank_index_env` to use a different variable. Set
`mms.collectives_interface` to select the CPU collectives interface, or omit it
to let the collectives library choose.

Run the driver in the batch script body, outside a scheduler step and on
the host where rank 0 will run. All ranks need to reach that hostname and use
the same case path and Python environment. The parent verifies all rank
outputs before publishing the run summary.
In either ranked mode, optionally set
`mms.rank_rss_limit_bytes` and `mms.run_timeout_seconds` for the
per-rank RSS cap and the launch wall-clock timeout. Omitting them leaves both
deck limits unset. The worker guard and coordinator lifecycle limits still apply.

At resolution 16, two owners in one process (`local`) agree with one owner
to 2.3e-14 relative after eight steps.

## Physical runs

A `[physical]` table replaces the manufactured run with an initial-value run
from a seeded state, `examples/inputs/fci_nodal_blob.toml`. `drbx run`
advances it with the manufactured run's SSPRK3 owner step, AFC limiter,
polarization and Ampère solves and wall laws, without sources. The time step is
0.9 of the step bound that `owner_timestep` returns. Give `steps` or `end_time`.
In `result.json`, a disabled diffusion coefficient has no time step limit.
Its entry in `positivity_bound` is `null`. The overall step must remain finite and positive.

The seed for (n, Te, Ti) is `background + amplitude * exp(-r**2 / width**2)`,
where r is the distance to `center = [u, theta]` on the logical disk
x = u cos(theta), y = u sin(theta), and u = 1 is the wall. Flows, the canonical
electron momentum and the vorticity start at zero. The seed is uniform in
eta, so it is a filament along the toroidal planes, not along the field: it
starts with parallel gradients that sound waves and parallel conduction
remove. The background is also the exterior state of the perpendicular wall
flux. With `floating_wall`, ions leave at the sound speed or faster, the
wall carries no current and the wall potential is the floating value.

`[physics]` sets tau, mu, rho_star, beta_hat (Ampère's law), nu (parallel
resistivity) and the parallel (`chi`) and perpendicular (`D`) diffusion
coefficients of (n, Te, Ti, Vi, Ve, vorticity). The defaults are the
manufactured-case values, and the manufactured run requires them.
`conducting_wall` is linearized about n = Te = Ti = 1 with tau = 1 and
mu = 1836, so a physical run with it requires those values. A built case
serves any rho_star, beta_hat, nu, chi and D. tau and mu are recorded in the
case, so changing them needs a new build.

The run writes the final state to `physical_run/<signature>/owners/` and
`result.json` with the time, step count, time step, wall time per step,
the particle content (the Hp-weighted sum of n) after each step and the
iterations of each polarization and Ampère solve. Runs use the local launch,
on CPU with any owner count or on one GPU with one owner.

With `history_every = k`, the run saves each owner's node ids and state, the
time, step, wall law and case id to `history/step-<step>/` every k steps. Each
entry is written under a hidden name and swapped into place only when complete,
preserving any previous checkpoint if a write fails. Set `restart` to one of
these folders; restarting from a different case id raises an error. The requested `steps` or `end_time` is an absolute
target. A target before the checkpoint raises an error. For a time target
the driver applies the new deck's step bound to the remaining interval
and shortens the last step if necessary.

The new deck supplies the coefficients and wall law. Switching to a
conducting wall applies its strong temperature condition before the first
stage. Older checkpoints without a wall law also get this projection for
a conducting restart. With the same deck, layout and fixed step sequence,
new checkpoints retain the float64 state without an extra projection.

In `result.json`, `start_step` and `start_time` identify the initial state,
and `steps` and `time` identify the final state. The `step_seconds` and
`solves` arrays cover only this segment. The `particles` array also includes
the initial sample.

The physical model lacks sheath heat transmission (the floating wall
removes no gamma n T c_s heat flux), Spitzer-Härm conduction (chi is
constant), implicit parallel conduction (the explicit bound sets the step),
neutrals and recycling, sources, and magnetic flutter.

## Accuracy

The following convergence measurements used the operator before the endpoint change.
HSX, floating wall, `wall_flat_temperature`, one owner, one A100. Hp-RMS error over all nodes
at \(t = 5\times10^{-3}\); \(p\) is the observed order from 16 to 32:

| Field | N = 16 | N = 24 | N = 32 | \(p\) |
| --- | ---: | ---: | ---: | ---: |
| \(n\) | 7.43e-3 | 4.38e-3 | 3.14e-3 | 1.25 |
| \(T_e\) | 2.13e-2 | 5.92e-3 | 2.49e-3 | 3.09 |
| \(T_i\) | 5.20e-3 | 2.50e-3 | 1.43e-3 | 1.86 |
| \(V_{\parallel i}\) | 0.175 | 0.115 | 7.74e-2 | 1.17 |
| \(w\) | 3.22 | 1.52 | 0.770 | 2.06 |
| \(\Omega\) | 8.95e-4 | 6.96e-4 | 5.62e-4 | 0.67 |
| \(V_{\parallel e}\) | 0.489 | 0.227 | 0.123 | 1.99 |
| \(\phi\) | 1.00 | 0.362 | 0.217 | 2.21 |
| \(A_\parallel\) | 1.63e-3 | 7.74e-4 | 4.02e-4 | 2.02 |

The error is accumulated spatial truncation error, dominated by the Dirichlet
wall closure of the \(V_{\parallel i}\)/\(V_{\parallel e}\) parallel diffusion,
which converges at order 0.6 in the outermost band (\(u > 0.95\)). The time step
does not matter: the default \(\Delta t\) and a fixed \(\Delta t = 2.5\times10^{-5}\)
give the same errors to 3 digits, and halving it at N = 16 changes none of them.

## Known limits

- A physical run starts from the seeded state of `[physical]`. Loading an initial
  state from a file is not implemented: setting `fci_nodal.initial_state` reports
  the missing physical-state loader. Per-owner and scheduler launches of physical runs, a physical sheath with
  current closure, IMEX stepping and coupled neutrals are not implemented.
- In parallel transport, the volume sum of the electron particle divergence in
  \(H_p\) equals the signed surface flux. The full particle budget also includes
  face dissipation, perpendicular terms, boundary loads and any manufactured source.
- The time step has no advective or wave limit (see Model); a smaller
  \(\chi\) raises \(\Delta t\) without any other check. The driver stops
  with `Nonfinite or nonpositive owner MMS state` when a stage leaves
  \(n, T_e, T_i > 0\).
- The MMS error grows between the two targets because of spatial truncation
  error; see [Accuracy](#accuracy).
- Multi-process owner runs fail; see
  [Running FCI nodal cases](fci_nodal_running.md#owners-and-launch-modes).
