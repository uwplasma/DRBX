# Running FCI nodal cases

This page shows how to build and run HSX manufactured cases. The model and its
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
- `build` fits the field, traces polygons, assembles the operators and publishes
  `case.nc`. `--verify-only` checks the deck settings and the published arrays.
- `run` prepares the manufactured solution, advances it in `mms_run`
  and prints `advanced <steps> MMS steps to t=<time>`. Exit status 3 means a
  segment budget paused the run; repeat the command to resume.
- `--set table.key=value` overrides one deck key (TOML value syntax; bare
  words are strings). Build placement uses `fci_nodal.build_devices`, and
  `fci_nodal.threads` sets the thread limit. Both can change without changing the
  scientific settings.

## A minimal deck

```toml
[model]
backend = "fci_nodal"              # selects this backend

[fci_nodal]
case_dir = "case"                  # case.nc, tracing checkpoints and MMS output
resolution = 16                    # perpendicular nodal resolution
symmetry = "nfp"                   # build one field period and replicate it
field_periods = 4                  # HSX; owners = 1 and threads = 2 by default

[geometry]
makegrid_path = "mgrid.nc"         # MAKEGRID archive
vessel_path = "vessel_hsx_flare.txt"
makegrid_currents = [10722.0, 10722.0, 10722.0, 10722.0, 10722.0, 10722.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
rings = 9                          # rings in the polygon band
resolution = [16, 16, 16]          # dense metric normalization grid

[field_filter]
max_harmonic_per_period = 3
samples_per_period = 64
table_grid = [257, 256, 1.02]      # radial, poloidal samples, max logical radius

[mms]
wall_law = "floating_wall"         # or "conducting_wall"
field_profile = "wall_flat_temperature"   # or "prescribed_wall_heat_flux"
max_steps = 3                      # omit to advance to t = 5e-3
```

Relative paths resolve from the deck file. The
[Deck Reference](decks.md#nodal-fci-manufactured-cases) lists every key; unknown keys are errors.

To refine in the toroidal direction, set `eta_planes = 32` in `[fci_nodal]` for
a 16 × 32 case. This count covers the full turn and defaults to `resolution`.
Use a fresh `case_dir` for each grid. Leave `geometry.resolution` fixed when
comparing grids to preserve the same reference magnetic field normalization.

For a timestep refinement check, repeat the run with `--set mms.dt_scale=0.5`.
Both runs use the same built case. Each scale has its own output directory
and restart identity. Omit `max_steps` to compare at the same target times.

## What a build costs

These build measurements use the former process-based implementation.
Resolution 16 ran on one 64-core EPYC 7763 node with W workers pinned to
cores `0..W-1` and the same thread limit. Memory is the peak proportional
set size (PSS) of the process tree.

| Workers | 1 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wall time, s | 2763 | 939 | 761 | 633 | 631 |
| Memory, GiB | 2.4 | 6.3 | 12.9 | 28.1 | 57.6 |

Scaling stops at 32 workers: 64 workers take the same time with twice the
memory. Geometry uses one process per source plane (4 at resolution 16), so it
takes 170 s at any count from 8 up; polygon tracing gains nothing past 32
workers; `perpendicular_operators` and `owner_inputs` use 1–4 cores at any
count. Each polygon worker holds about 0.9 GiB in these measurements.

Larger resolutions, 64 workers, one build each. "Full" is a build from scratch
(PSS); "from polygon" reused the metric and field table, which do not depend
on the resolution (about 180 s), and ran beside 2–4-core GPU runs on the same
node (summed RSS, which counts shared pages more than once):

| Resolution | Full: s, GiB | From polygon: s, GiB | Case on disk |
| ---: | ---: | ---: | ---: |
| 24 | 857, 53.8 | 748, 62.2 | 3.4–3.7 GB |
| 32 | | 1032, 76.0 | 8.6 GB |
| 40 | | 1312, 70.9 | 16 GB |
| 48 | 2059, 73.4 | | 24 GB |

`owner_inputs` runs on one core and takes 24 s at 16 and 126–192 s from 24 up;
it is repeated for every owner count.

## What a step costs

Mean SSPRK3 step time over steps 2–8 with `threads = 16` on one node with
64 cores and four A100-40GB. The CPU and single-GPU columns use one owner.
The four-GPU column uses four owners in one process.

| Resolution | Grid nodes | CPU, s | One A100, s | Four A100, one process, s |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 4,064 | 1.51 | 0.238 | |
| 24 | 12,960 | 5.4 | 0.41 | 0.32 |
| 32 | 30,464 | 9.7 | 0.88 | 0.48 |
| 40 | 58,560 | 22.9–23.4 | 1.33–1.36 | 0.58–0.59 |
| 48 | 101,088 | 46.1 | 2.29 | 0.86 |

The grid holds about 0.9 N³ nodes. One CPU owner keeps 4–5 cores busy at
every size and costs 0.32–0.46 ms per node per step. The A100 keeps a kernel
resident 53 % of the time at 16 and 79–98 % from 24 up, at 23 µs per node per
step from 40; the XLA allocator reserves 16.5 GiB at 40 and 48. GPU and CPU
states agree to 2e-14–8e-14 after 8 steps. Before the first step a run spends
18–49 s in `wall_data` and 26 s (16) to 145 s (48) in `mms_prepare`, on CPU.
The stage worker disables the JAX compilation cache, forces float64 and replaces
`XLA_FLAGS`.

`fci_nodal.threads` sets the OpenMP/BLAS/NPROC variables of each stage process;
it neither caps nor pins the XLA thread pool. Use 16 on a node; the default
`threads = 2` gave 2.56 s per step at resolution 16 (one run). A GPU run needs
a CUDA build of the installed jax version.

## Owners and launch modes

Owners split the eta planes into slabs of at least four planes, so
`owners <= eta_planes / 4`. Perpendicular resolutions must be multiples of 8 from 16 up
(`Zernike core-ring layout needs n divisible by 8`). Build each owner count in
its own `case_dir`.

Cases at resolution 32 and above also support multiple owners. On CPU, the
default `local` launch uses one process and one JAX device per owner. The
`per_owner` and `scheduler` launch modes use one CPU process per owner.
In the CPU benchmarks below, every multi-owner state agreed with one owner
to 8.5e-14 after eight steps.

| Resolution | One owner, s | Best on one node, s | Owners, launch | Two nodes, s | Four nodes, s |
| ---: | ---: | ---: | --- | ---: | ---: |
| 16 | 1.51 | 0.96 | 4, local | | |
| 24 | 5.4 | 2.85–3.00 | 6, local | 3.4–3.5 | 3.4–3.5 (4 owners) |
| 32 | 9.7 | 3.91 | 8, scheduler | 3.71–3.73 | 3.85–3.87 |
| 40 | 22.9–23.4 | 6.19–6.26 | 8, scheduler | | |
| 48 | 46.1 | 6.85 | 8, scheduler | 5.86 | 5.94 |

A multi-owner step does not go below about 3 s at 24 and 32 or about 6 s at
40 and 48, whatever the owner count, so more owners pay only when one owner
takes several times that: 1.6x at 16, 1.9x at 24, 2.5x at 32, 3.7x at 40 and
6.7x at 48 on one node. Two owners in one process can be slower than one
(11.5 s against 9.7 s at 32). From four owners up, `scheduler` ranks beat
`local` (6.3 s against 10.5 s with 8 owners at 40) and `per_owner` is 5–20 %
slower than `scheduler`. A second or fourth node gives nothing at 24 and 32
and 15–25 % at 48, because the work per rank does not change.

![Build time per stage against workers, step time against grid nodes, and CPU speedup against owners](media/fci_nodal_scaling.png)

### Several GPUs on one node

Set `mms.launch_mode = "local"` and `mms.device = "gpu"` for a multi-owner GPU
advance. Owner 0 uses the first GPU that JAX sees, owner 1 uses the second, and
so on. Reserve at least one visible GPU per owner and install a GPU-enabled
JAX build. The default `mms.device = "auto"` selects CPU for multi-owner runs.

For example, build a resolution 32 case with four owners using the HSX deck
and its MAKEGRID archive, then run it with four GPUs visible to JAX. Use the
same resolution, owner count and case directory for both commands.

```bash
drbx build examples/inputs/fci_nodal_mms.toml \
    --set fci_nodal.resolution=32 --set fci_nodal.owners=4 \
    --set fci_nodal.case_dir=../../output/nodal_mms_n32_4owners
drbx run examples/inputs/fci_nodal_mms.toml \
    --set fci_nodal.resolution=32 --set fci_nodal.owners=4 \
    --set fci_nodal.case_dir=../../output/nodal_mms_n32_4owners \
    --set mms.launch_mode=local --set mms.device=gpu
```

### Several nodes on a Slurm cluster

Run the driver in the batch script on the first node of the allocation and set:

```toml
[mms]
launch_mode = "scheduler"
collectives_interface = "<high-speed network interface>"
rank_command = ["srun", "--overlap", "-N", "<nodes>", "-n", "<owners>",
                "--ntasks-per-node", "<owners per node>",
                "--cpus-per-task", "<hardware threads per node / owners per node>",
                "--gpu-bind=none", "--cpu-bind=cores"]
```

`srun`'s block distribution puts rank 0 on the driver host, which the launcher
requires. If the script itself runs inside an `srun` step (for example from
`salloc`), unset every `SLURM_*` variable except `SLURM_JOB_ID` first, or the
inner `srun` fails with `Only allocated 1 nodes asked for 2`. Do not run two
runs of one `case_dir` at the same time.

## Limits the code enforces

The CLI prints `<deck>: <message>` and exits:

| Setting | Message |
| --- | --- |
| `mms.device = "gpu"`, fewer visible GPUs than owners | `<owners> owner(s) need <owners> visible GPU(s); JAX sees <visible>.` |
| `mms.device = "gpu"`, ranked launch | `[mms] GPU runs require local launch mode` |
| fewer than four planes per owner | `Owner export requires at least four eta planes per owner` |
| `eta_planes` not a multiple of `field_periods` with `nfp` | `Eta planes must divide into whole copies` |
| `mms.stop_after_first` away from resolution 16 | `First-milestone control is resolution 16 only` |
| `run` before `build` | `No published case at <case_dir>. Run drbx build with this deck first.` |

## Batch scripts

`examples/fci_nodal/laptop_build_run.sh` builds on the local CPU and runs three
steps. `examples/fci_nodal/slurm_build_run.sh` builds on one node and runs 39
steps on one GPU. Replace its account and partition placeholders.

## Open pull requests

Related work includes #165 (differentiable RHS), #166 (physical driver),
#167 (history and restart), and #168 (JAX compatibility).
