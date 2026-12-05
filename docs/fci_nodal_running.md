# Running FCI nodal cases

This page runs the resolution 16 HSX manufactured case. The model and its
[known limits](fci_nodal.md#known-limits) are in
[FCI nodal manufactured solutions](fci_nodal.md). Install with `pip install -e .`
(Python 3.10 or newer). The vessel file is in `examples/inputs/hsx/`; supply
the MAKEGRID archive in the deck or with `--set geometry.makegrid_path=...`.

## Commands

```bash
drbx inspect examples/inputs/fci_nodal_mms.toml
drbx build examples/inputs/fci_nodal_mms.toml [--set table.key=value ...] [--verify-only]
drbx run examples/inputs/fci_nodal_mms.toml [--set table.key=value ...]
```

- `inspect` validates the deck and prints the resolved options. It takes no `--set`.
- `build` creates or resumes the stages `metric`, `field_table`, `polygon`,
  `geometry`, `parallel_operators`, `perpendicular_operators` and
  `owner_inputs`, then prints `published <receipt>`. Repeating it with the same
  settings checks the receipts and returns.
- `run` prepares `wall_data` and `mms_prepare`, advances the MMS in `mms_run`
  and prints `advanced <steps> MMS steps to t=<time>`. Exit status 3 means a
  segment budget paused the run; repeat the command to resume.
- `--set table.key=value` overrides one deck key (TOML value syntax; bare
  words are strings). Pass the same `geometry.workers` and `parallel.workers`
  to `build` and `run`: `run` refuses other values with
  `Built case geometry options differ from the deck: workers`.

## A minimal deck

```toml
[model]
backend = "fci_nodal"              # selects this backend

[fci_nodal]
case_dir = "case"                  # build products, receipts, MMS output
resolution = 16                    # nodal resolution = number of eta planes
symmetry = "nfp"                   # build one field period and replicate it
field_periods = 4                  # HSX; owners = 1 and threads = 2 by default

[geometry]
makegrid_path = "mgrid.nc"         # MAKEGRID archive
vessel_path = "vessel_hsx_flare.txt"
makegrid_currents = [10722.0, 10722.0, 10722.0, 10722.0, 10722.0, 10722.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
rings = 9                          # rings in the polygon band
resolution = [16, 16, 16]          # dense metric output grid
workers = 8                        # polygon tracing and geometry processes

[field_filter]
max_harmonic_per_period = 3
samples_per_period = 64
table_grid = [257, 256, 1.02]      # radial, poloidal samples, max logical radius

[parallel]
workers = 8                        # indexed parallel construction processes

[mms]
wall_law = "floating_wall"         # or "conducting_wall"
field_profile = "wall_flat_temperature"   # or "prescribed_wall_heat_flux"
max_steps = 3                      # omit to run 39 steps to t = 5e-3
```

Relative paths resolve from the deck file. The
[Deck Reference](decks.md#nodal-fci-manufactured-cases) lists every key; unknown keys are errors.

## What a build costs

| Machine | Workers | Wall time | Memory |
| --- | ---: | ---: | --- |
| one 64-core node (EPYC 7763) | 64 | 649–674 s (4 builds) | about 60 GiB (PSS) |
| same node, 8 pinned cores | 8 | 954 s | |
| 14-core laptop, loaded by other work | 12 | 867 s | 3.1 GiB peak per worker |

At 64 workers the stages take, in seconds: metric 103–109, field_table 80,
polygon 183–206, geometry 182–184, parallel 31–38, perpendicular 27,
owner_inputs 22–24. Geometry uses one process per source plane (4 here), so it
takes about 180 s at any count from 8 up. Each worker loads the metric and
field table, about 1 GiB: set both `workers` keys to
`min(physical cores, 32, available RAM / 1.2 GiB)`. Worker and thread counts
are part of each stage's identity, so changing them rebuilds instead of resuming.

## What a step costs

| One SSPRK3 step, resolution 16 (4,064 nodes) | Seconds |
| --- | ---: |
| one A100, `mms.device = "gpu"` | 0.23–0.24 |
| CPU, one 64-core node, `fci_nodal.threads` 16 to 128 | 1.45–1.59 |
| CPU, same node, default `threads = 2` | 2.56 (one run) |

Both devices are under-used at this size: the CPU step keeps 2–5 cores busy
whatever the thread setting, and the A100 runs at 12–22 % SM utilisation
(22,659 kernels of about 3 µs per RHS). GPU and CPU agree to 4e-14. Before the first step a run spends 8–14 s in `wall_data`, 22–50 s in
`mms_prepare` and about 20 s compiling. The stage worker disables the JAX
compilation cache, forces float64 and replaces `XLA_FLAGS`.

`fci_nodal.threads` sets the OpenMP/BLAS/NPROC variables of each stage process;
it neither caps nor pins the XLA thread pool. Use 16 on a node. A GPU run needs
a CUDA build of the installed jax version.

## Owners and launch modes

Owners split the eta planes into slabs of at least four planes; build each
owner count in its own `case_dir`. Step time on one 64-core node, two runs, `threads = 16`:

| Owners in one process (`launch_mode = "local"`) | 1 | 2 | 4 |
| --- | ---: | ---: | ---: |
| Seconds per step | 1.5–1.6 | 1.6–1.7 | 0.94–1.03 |

On this commit, `per_owner` and `scheduler` launches with more than one owner,
on one node or several, stop before the first step with
`Q construction leaf checksum differs: .../wall_ids.npy` (fixed in open PR #169).

## Limits the code enforces

The CLI prints `<deck>: <message>` and exits:

| Setting | Message |
| --- | --- |
| `mms.device = "gpu"`, `owners` > 1 | `[mms] GPU runs require exactly one owner` |
| `mms.device = "gpu"`, ranked launch | `[mms] GPU runs require local launch mode` |
| `owners` > 1 at `resolution` >= 32 | `N32 and higher use one owner only` |
| fewer than four planes per owner | `Owner export requires at least four eta planes per owner` |
| `resolution` not a multiple of `field_periods` with `nfp` | `Eta planes must divide into whole copies` |
| `mms.stop_after_first` away from resolution 16 | `First-milestone control is resolution 16 only` |
| `run` before `build` | `No published case at <case_dir>. Run drbx build with this deck first.` |

## Batch scripts

`examples/fci_nodal/laptop_build_run.sh` builds with 8 workers and runs 3 steps.
`examples/fci_nodal/slurm_build_run.sh` builds with 64 workers on one node and
runs 39 steps on one GPU; replace its account and partition placeholders.

## Open pull requests

Open PRs against `backend_dev` change parts of this page: #164 (`run` with other
worker counts), #165 (differentiable RHS), #166 (physical driver), #167 (its
history and restart), #168 (wider jax range), #169 (multi-process owner runs).
