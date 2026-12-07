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
| `[geometry]` | Device paths and currents, polygon `rings` and `polygon_trace_substeps`, dense metric `resolution`, fixed map and fit settings. |
| `[field_filter]` | `max_harmonic_per_period`, `samples_per_period` and `table_grid` set the shared field table. |
| `[mms]` | `wall_law` selects `conducting_wall` or `floating_wall`. `field_profile` selects `wall_flat_temperature` or `prescribed_wall_heat_flux`. `max_steps` caps the advance. `capture_static_rhs` records the initial RHS. Owner launch options configure process and device placement. |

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
and the fit stored in the tracing checkpoint. New cases store the wall-hit
coordinates in NetCDF so another host can use the same observations. Earlier
cases recover these coordinates by replaying the original ray calls. The run
returns the owner state directory and summary fields.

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
| `owners/<id>/parallel/{nodal,faces,wall_hits,mass_solve}` | Sparse weak forms, face quadrature, interpolation, wall observations and local mass factors |
| `owners/<id>/{perpendicular,mass,wall,limiter}` | Metric and SBP coefficients, parallel mass, boundary maps and flux-correction connectivity |

The runtime reconstructs coordinates and quadrature weights from the layout.
It uses the same stored stiffness for parallel diffusion and the limiter.
Each owner also stores its rows of the nodal transposes `CT` and `BT`.
The Dirichlet stiffness includes the wall contribution. The velocity update
combines the prescribed wall load and stiffness action before dividing by
the perpendicular mass.
MMS restores the fitted continuous field and replays the ray checkpoints to recover
physical wall hit points before advancing the selected wall law.

Polygon construction keeps its meshes, quadrature, wall rows and repaired
geometry in the build process. Dense ray checkpoints live in the case's
`tracing/` directory. Each source plane appends its batches to one indexed
`.gds` file per tracing phase. The header of `calls.journal` stores the fitted
metric, sampled field table, interpolation coefficients and magnetic-field
normalization once. Its SHA-256 digest binds this fit to `case.nc`. After
flushing a complete call, the controller appends its seed keys, byte ranges
and checksums. A restart restores the same fitted field, recomputes the
polygons and replays the committed rays in their original order. A read-only
replay checks the original inputs and fit identity.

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

An owner holds a contiguous slab of whole toroidal (eta) planes. The perpendicular and parallel operators
use the same slab boundaries and canonical nodal order. Each owner must
hold at least four planes. For example, at resolution 16 with two owners, the slabs
have eight planes each.

Omit `owners` for one slab, or set it in `[fci_nodal]` to split the full
layout into several slabs. Use a separate case directory when changing the
owner count.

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

Set `mms.face_record_chunk` to control the number of face records evaluated in
each scan step. This setting is part of the run and checkpoint identity. The
default `mms.device = "auto"` uses GPU for local launch when JAX can see one GPU
per owner. It uses CPU for ranked launch or when local GPU capacity is
insufficient. Each run prints the resolved device, launch mode, and owner count.
Set `mms.device = "cpu"` or `mms.device = "gpu"` to force that device. Use a
GPU-enabled JAX installation and set `XLA_PYTHON_CLIENT_PREALLOCATE=false` to
avoid reserving most of each GPU's memory. The MMS GPU workers set that variable.

Each right-hand-side evaluation starts with the analytic parallel characteristic
roots. When a face or wall record needs bracketed recovery, the worker repeats
that evaluation with the full program. Set `mms.ampere_preconditioner = "plane"`
to switch from the default shifted plane preconditioner for the owner PCG solve.

With `mms.launch_mode = "local"` (default), a single process uses one JAX device
per owner. With `"per_owner"`, each owner uses its own process and device
on one machine, coordinated over loopback. With
`"scheduler"`, the driver appends a rank entry to `mms.rank_command`
and invokes it once. Supply the command and its arguments as a TOML list.
The command must start exactly one task per owner, pass the appended command
to every task, supply a unique zero-based task index, and wait for the team.
By default the launcher reads the index from `SLURM_PROCID`. Set
`mms.rank_index_env` to use a different variable. Set
`mms.collectives_interface` to select the CPU collectives interface, or omit it
to let the collectives library choose.

A measured placement profile can select the owner layout at build time and
choose the device, launcher, and Ampère preconditioner at run time. Set
`mms.placement_profile` to a JSON profile measured with the target allocation.
Set `fci_nodal.owners`, `mms.launch_mode`, or `mms.ampere_preconditioner` to
`"auto"` for each setting to select. Explicit settings limit the candidate rows.
Runs use the owner count already stored in `case.nc`. For a scheduler command
with an automatic owner count, put `"{owners}"` in the argument list where
the task count belongs.

The profile contains `jax_version` and `cpu_model` strings, a `sources` object with the
`makegrid` and `vessel` SHA-256 digests, and a `runs` list. Each run includes
the resolution, symmetry, field periods, threads, and deck settings for geometry
(`geometry_resolution`, `rings`, `currents`), field filter, and MMS
(`field_profile`, `wall_law`, `capture_static_rhs`, `face_record_chunk`,
`ampere_rtol`, `stop_after_first`). Include `owners`, `device`, `launch_mode`,
`ampere_preconditioner`, and `steps`. GPU rows also include `gpu_models` in
JAX device order for the GPUs used on one node. If the benchmark sets
`XLA_PYTHON_CLIENT_ALLOCATOR`, record its value as `gpu_allocator`.
Record `TF_FORCE_UNIFIED_MEMORY` and `XLA_CLIENT_MEM_FRACTION`, when set,
as `gpu_unified_memory` and `gpu_memory_fraction` strings. GPU rows that omit
these fields require the default memory settings. Include `nodes` for scheduler
rows and use a homogeneous allocation for multi-node GPU runs. The estimate
adds `setup_seconds` and `first_step_seconds` to `warm_step_seconds` for each
remaining step up to `mms.max_steps`. Without a step limit, the driver
compares warm step times. Use the same reference preparation path when
comparing capped runs. Use rows with a measured
`maximum_relative_state_difference` against a one-owner CPU reference.
When no compatible row is available, the driver uses the usual defaults.

For ranked GPU runs, set `mms.device = "gpu"` and allocate one GPU per rank.
An explicitly bound scheduler task uses its visible GPU. Otherwise each task
uses its node-local GPU index from `SLURM_LOCALID` in a Slurm allocation.
Owners are part of the built case. With at least four eta planes per owner,
runs at resolution 32 and above can use multiple owners.

Run the driver in the batch script body, outside a scheduler step and on
the host where rank 0 will run. All ranks need to reach that hostname and use
the same case path and Python environment. The parent verifies all rank
outputs before publishing the run summary.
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

## Not supported

This backend runs manufactured solutions only. The following workflows are
outside its interface.

- Physical initial states and physical time evolution, including restart,
  checkpoints and snapshots. Setting `fci_nodal.initial_state` reports
  the missing physical-state loader and layout validation.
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
