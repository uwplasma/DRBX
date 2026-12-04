# FCI nodal manufactured solutions and physical runs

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
and has magnetic flutter off.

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
| `[fci_nodal]` | `case_dir` holds build and run products. `resolution` sets the nodal resolution and number of eta planes. `symmetry` and `field_periods` set the geometry layout. `owners` sets the number of owner slabs and defaults to one. `threads` is a positive integer and defaults to two. |
| `[geometry]` | Device paths and currents, polygon `rings`, dense metric `resolution`, fixed map and fit settings and polygon trace and geometry build `workers`. |
| `[parallel]` | Build `workers` for indexed parallel construction. |
| `[field_filter]` | `max_harmonic_per_period`, `samples_per_period` and `table_grid` set the shared field table. |
| `[mms]` | `wall_law` selects `conducting_wall` or `floating_wall`. `field_profile` selects `wall_flat_temperature` or `prescribed_wall_heat_flux`. `max_steps` caps the advance. `capture_static_rhs` records the initial RHS. Owner launch options configure CPU execution. |

Set the MAKEGRID and vessel paths in `examples/inputs/fci_nodal_mms.toml`.
The example uses the shipped vessel and an external MAKEGRID archive.
Its dense metric output grid is `[16, 16, 16]`. The fit sample grid and
metric mesh are fixed at `[8, 9, 8]` and `[64, 64, 64]`. Relative paths
resolve from the deck file. Override a setting with `--set table.key=value`.

```bash
drbx inspect examples/inputs/fci_nodal_mms.toml
drbx build examples/inputs/fci_nodal_mms.toml
drbx build examples/inputs/fci_nodal_mms.toml --verify-only
drbx run examples/inputs/fci_nodal_mms.toml
```

`inspect` shows the resolved deck and case options. `build` creates or
resumes the case and publishes it. `build --verify-only` checks the published
receipt chain and deck build settings without rebuilding. `run` uses
that publication and starts from the exact manufactured initial state.
The case can reuse matching MMS receipts. Changing the MMS field profile or step
controls can reuse the built geometry and operators.

The Python case API is available through `drbx.fci_nodal.case`.
`build_case(options, case_dir)` takes a `CaseOptions` and returns
`owner_inputs/receipt.json`. `run_mms(case_dir, mms_options)` uses that
receipt and returns the owner state directory and summary fields.

Set `[field_filter].filter_map = true` only for filtered verification
geometry. It keeps the field filter’s eta harmonics in the solved map’s
R, Z and phi−eta channels and fits a Fourier–Zernike map to the result.
In the resolution 16 HSX check, the raw field and plane normal had a
tangent of their angle of about 0.03 RMS, rising to about 0.08 at the
edge. The u = 1 surface followed the vessel to about 2 mm RMS.

## Build products

| Stage | Products |
| --- | --- |
| `metric` | `hsx_metric_*.npz` with the dense metric, evaluator data and reference magnetic field |
| `field_table` | `field_table_*.npz` shared by geometry and operators |
| `polygon` | Polygon geometry, merged wall rows, face flux and wall rows bound by `polygon_case.json` |
| `geometry` | Indexed bulk and polygon faces, wall rows, fits and provenance |
| `parallel_operators` | Indexed owner construction with per-plane parallel rows and moment-reduced face quadrature recipe |
| `perpendicular_operators` | Owner perpendicular reference and SBP leaves with a build report |
| `owner_inputs` | Receipt binding those build inputs and the owner parallel application products |
| `wall_data` | Wall rows, limiter graph and routing by owner |
| `mms_prepare` | Prepared parallel geometry and conducting_wall/floating_wall manufactured_field_data rows by owner |
| `mms_run` | Final state by owner, `result.json`, and `mms_errors.json` |

During polygon construction, each plane that traces new rays writes its batches
to a single indexed `.gds` file for that phase. The ray ledger records each
batch's file, byte range, checksum and ordered keys. Workers can reopen an
exact ray by seed and direction and select fields such as wall position.
The coordinator publishes a completed private file before committing its
ledger entries. Routes can also reopen older per-batch `.npz` entries.

During wall refinement, a plane side reuses its saved order-8 and order-16
flux integrals when the evaluation plane, quadrature rules and ordered wall
triangles match. The route binds the metric and field table. Reuse restores
the field extrema from those evaluations. Wall-ray lookups and row assembly
still run against the current ray ledger.

`mms_errors.json` gives common-Hp RMS and maximum node errors against the exact
solution by field and region at each reached target. It records the first step
wall time and the mean over subsequent steps, excluding target diagnostics.

Local single-owner MMS runs checkpoint accepted states at targets and every
600 seconds by default. In `[mms]`, `checkpoint_interval_seconds` changes that
interval. `segment_steps` and `segment_wall_seconds` limit an invocation while
`max_steps` remains the total limit. On exit status 3, repeat the same deck to
resume. The segment controls are available for local single-owner runs.

The parallel operator uses the absolute-flux action and its analytic derivative in
`operators/parallel/absolute_flux.py`. Wall preparation evaluates the magnetic
field direction through `evaluators/magnetic_field.py`, also used for
metric differentiation in geometry and parallel construction. MMS preparation
evaluates its divergence.

Set `geometry.workers` for polygon ray tracing and indexed geometry construction.
Polygon ray batches keep their original sizes and order. One worker runs the
planes serially in the stage process. Higher counts use up to one spawned
process per source plane in each phase and publish in plane order. When each
plane process can be assigned at least two tracer children, it reuses that pool
across phases. Plane processes and their tracer children share the
`geometry.workers` limit. Global balance, projection, tiling, assembly and
merge run in the stage process. Set `parallel.workers` for indexed parallel
construction. Both settings default to one. `fci_nodal.threads` sets the library thread limit per process in
the other build stages and in MMS preparation and execution. Polygon and geometry
keep one thread per process. A run can select a different thread count using the
existing build. Each producer receipt records that stage's settings.
MMS execution uses the owner count independently.

## Owner-sharded builds and MMS

An owner holds a contiguous slab of whole toroidal (eta) planes. The perpendicular and parallel operators
use the same slab boundaries and canonical nodal order. Each owner must
hold at least four planes. For example, at resolution 16 with two owners, the slabs
have eight planes each.

Omit `owners` for one slab, or set it in `[fci_nodal]` to split the full
layout into several slabs. Use a separate case directory when changing the
owner count.

The build publishes `owner_inputs/receipt.json` with the indexed geometry,
shared metric and field table, direct perpendicular slabs, and owner parallel construction and
application products. Per-owner inputs include perpendicular metric and setup leaves,
parallel operator rows and face records, wall and AFC data, and prepared manufactured
data. Some slab files include periodic halo planes. The run writes
`node_ids.npy` and the final state `nodal_state.npy` under each owner's directory in
`mms_run/attempt-*/owners/`. With `mms.capture_static_rhs = true`,
each owner also writes `static_rhs.npz` with the raw and manufactured initial
right-hand sides. The attempt has a shared `result.json` with scalar summaries.

Indexed geometry schema `drbx.geometry.partitioned.v4` stores builder frame
locations and checksums in `index.sqlite`. Sharded builds publish one immutable
`geometry.gds` container per nonempty builder part. Reads verify the checksums
of the selected frames. Case receipts bind the index and container files by
content. New geometry omits the physical cell volume, its moments and its centroid.
The parallel operator computes its nodal mass from face weights and wall contributions.
New cases can also read and adopt version 2 and 3 geometry.

`mms/evolved.py` assembles manufactured stages in `owner_stage` and
constructs the conducting_wall and floating_wall wall data. `mms/cache.py` validates and places
prepared manufactured_field_data rows on the owner layout. The conducting_wall and floating_wall closures are
created from the residual and exterior state for each stage.

Set `mms.face_record_chunk` to a positive integer to control the number of face
records evaluated in each scan step of the advance. When omitted, the run uses
the value stored in the built operators. The override is part of the run receipt
and checkpoint identity. Set `mms.device = "gpu"` to advance on the first
visible GPU with local launch and one owner. CPU is the default, and build,
wall data and preparation run on CPU. GPU results agree with CPU results to
round-off, with last-bit differences expected. Supply a GPU-enabled JAX
installation matching the installed JAX version. DRBX does not install it.

On GPU, each right-hand-side evaluation starts with the analytic parallel
characteristic roots, with the bracketed recovery branch omitted. If any
face or wall record needs recovery, the worker repeats that evaluation with
the full program and uses its result. Keep the face-record chunk at the
stored value on GPU because the full program is slow with larger chunks.

With `mms.launch_mode = "local"` (default), a single process uses one JAX CPU
device per owner. With `"per_owner"`, the advance uses one process and one CPU
device per owner, coordinated over loopback on one machine. With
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
outputs before writing the run receipt.
In either ranked mode, optionally set
`mms.rank_rss_limit_bytes` and `mms.run_timeout_seconds` for the
per-rank RSS cap and the launch wall-clock timeout. Omitting them leaves both
deck limits unset. The worker guard and coordinator lifecycle limits still apply.

Single-machine checks at resolution 16 used saved spline/exact inputs for wall_flat_temperature floating_wall.
They exercised adopted one- and two-owner cases and a direct two-owner
build from saved upstream products. A two-process loopback check compared
the static raw and manufactured RHS and the third-step state per owner
with the single-process owner run. The corresponding arrays matched byte
for byte. Cold owner builds with fresh tracing, multi-node runs, other
resolutions, additional owner layouts, and owner runs for other wall
field profiles or wall laws are outside this evidence.
Scheduler argument dispatch, rank identity and deck routing have data-free
coverage. The opt-in resolution 16 scheduler comparison uses a local task command.
Live scheduler-mode runs and cross-host comparisons are pending.

## Physical runs

A `[physical]` table replaces the manufactured run with an initial-value run
from a seeded state, `examples/inputs/fci_nodal_blob.toml`. `drbx run`
advances it with the manufactured run's SSPRK3 owner step, AFC limiter,
polarization and Ampère solves and wall laws, without sources. The time step is
0.9 of the AFC positivity bound. Give `steps` or `end_time`.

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
serves any coefficients: tau and mu replace the values recorded in the parallel
products, which enter no stored row. A change reruns only the wall data stage.

The run writes the final state to `physical_run/attempt-*/owners/` and
`result.json` with the time, step count, time step, wall time per step,
the particle content (the Hp-weighted sum of n) after each step and the
iterations of each polarization and Ampère solve. Runs use the local launch,
on CPU with any owner count or on one GPU with one owner.

With `history_every = k`, the run saves each owner's node ids and state, with
the time and step, to `history/step-<step>/` in the run attempt every k steps.
Each entry is written under a hidden name and renamed when complete, so a
listed entry is whole. Set `restart` to such a folder to continue from it;
`steps` and `end_time` remain totals. The step uses no time-dependent data
and the saved state is the float64 state itself, so a restarted run ends
with the same bits as an uninterrupted one. The coefficients and wall law
of the restarted run are taken from its own deck.

The physical model still lacks sheath heat transmission (the floating wall
removes no gamma n T c_s heat flux), Spitzer–Härm conduction (chi is
constant), implicit parallel conduction (the explicit bound sets the step),
neutrals and recycling, sources, and magnetic flutter.

## Not supported

The following workflows are outside this backend's interface.

- Loading an initial state from a file. Setting `fci_nodal.initial_state`
  reports the missing physical-state loader and layout validation.
- Physical runs with per-owner processes or a scheduler launch.
- A physical sheath wall model with current closure.
- Implicit–explicit (IMEX) time stepping.
- Coupled neutral transport and recycling.

## Verification status

Verification coverage for this backend is limited to resolution 16. A spline-map
order-of-accuracy study is still outstanding.

### One resolution 16 example on a Mac laptop

A cold spline/exact resolution 16 `nfp` case with CPU float64 reached three wall_flat_temperature floating_wall
SSPRK3 steps in about 56 min 28 s. It traced 158,733 rays. Peak RSS was
2.747 GiB in the metric stage. Tracing stages used one library thread.
These figures describe the archived gathered build on one laptop. That build
spent 758.577 s and traced 29,970 rays in the retired wall-entry stage.
The archived nodal reference and magnetic companion stages took 0.996 s
and 3.848 s, respectively.

| Stage | Seconds | Peak RSS (GiB) | Rays |
| --- | ---: | ---: | ---: |
| Metric and cold spline fit | 175.459 | 2.747 | 0 |
| Field table | 133.646 | 0.947 | 0 |
| base polygon and wall classification/repaired polygon and merged wall rows | 1,129.557 | 1.330 | 71,579 |
| Indexed geometry | 1,051.894 | 1.020 | 57,184 |
| parallel operators | 32.342 | 1.081 | 0 |
| perpendicular bundle | 33.586 | 1.547 | 0 |
| Publish | 6.445 | 0.246 | 0 |
| Wallfix preparation | 19.899 | 0.924 | 0 |
| Wallfix floating_wall static and three steps | 26.639 | 1.578 | 0 |

The time step was 1.31506e−4 and the positivity bound was 1.46117e−4 in
normalized units. The third step ended at 3.94517e−4.
