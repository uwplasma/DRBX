"""Memory available to the build on its coordinating host."""
import os
from pathlib import Path

import psutil


def _cgroup_headroom(root=Path("/sys/fs/cgroup"), membership=Path("/proc/self/cgroup")):
    # Include enclosing job limits when the process runs in a nested step.
    try:
        lines = membership.read_text().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        _, controllers, relative = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        base = root / "memory" if controllers else root
        group = base / relative.lstrip("/")
        limit, usage = (("memory.limit_in_bytes", "memory.usage_in_bytes") if controllers else
                        ("memory.max", "memory.current"))
        for path in (group, *group.parents):
            if not path.is_relative_to(base):
                break
            try:
                # Slurm's task_<n> level caps one task; the levels above it are shared.
                yield (max(0, int((path / limit).read_text()) - int((path / usage).read_text())),
                       path.name.startswith("task_"))
            except (OSError, ValueError):
                continue


def local_tasks():
    """Tasks of this run on this node (Open MPI or Slurm); each plans its own build."""
    local = os.environ.get("OMPI_COMM_WORLD_LOCAL_SIZE", "")
    if local.isdecimal() and int(local) > 0:
        return int(local)
    # Slurm lists tasks per node as "4(x2),2"; take the largest node.
    counts = [entry.split("(")[0] for entry in os.environ.get("SLURM_STEP_TASKS_PER_NODE", "").split(",")]
    return max([int(c) for c in counts if c.isdecimal() and int(c) > 0], default=1)


def _solvax_memory():
    """SOLVAX's ``available_memory`` (absent before SOLVAX 0.39.0) and whether it takes ``local_tasks``."""
    from inspect import signature

    import solvax

    reader = getattr(solvax, "available_memory", None)
    return reader, reader is not None and "local_tasks" in signature(reader).parameters


def _legacy_limit(tasks):
    """Shared limits divided among ``tasks``, per-task caps as they are, and older SOLVAX's figure divided."""
    shared, own = [psutil.virtual_memory().available], []
    for headroom, per_task in _cgroup_headroom():
        (own if per_task else shared).append(headroom)
    env, rss = os.environ, psutil.Process().memory_info().rss
    per_cpu = int(env.get("SLURM_MEM_PER_CPU", 0)) << 20
    if node := int(env.get("SLURM_MEM_PER_NODE", 0)) << 20:
        shared.append(max(0, node - rss))
    elif per_cpu and env.get("SLURM_CPUS_PER_TASK", "").isdecimal():
        own.append(max(0, per_cpu * int(env["SLURM_CPUS_PER_TASK"]) - rss))
    elif per_cpu:
        shared.append(max(0, per_cpu * int(env.get("SLURM_CPUS_ON_NODE", 1)) - rss))
    reader, _ = _solvax_memory()
    try:
        free = None if reader is None else reader()
    except Exception:  # noqa: BLE001  (a cgroup or rlimit file that cannot be read)
        free = None
    if free is not None:
        shared.append(free)
    return min([min(shared) // tasks, *own])


def available_budget(requested=None, *, tasks=None):
    """Four fifths of the host memory one local task may plan for, or ``requested`` if it fits."""
    if requested is not None and (type(requested) is not int or requested <= 0):
        raise ValueError("memory_budget_bytes must be a positive integer")
    tasks = local_tasks() if tasks is None else tasks
    reader, splits = _solvax_memory()
    limit = None
    if splits:  # SOLVAX divides shared limits among the tasks and keeps per-task ones
        try:
            limit = reader(local_tasks=tasks)
        except Exception:  # noqa: BLE001  (a cgroup or rlimit file that cannot be read)
            limit = None
    if limit is None:
        limit = _legacy_limit(tasks)
    if requested is not None and requested > limit:
        raise MemoryError(f"Requested {requested} build bytes, available {limit}")
    return requested or (4 * limit // 5)


class BuildBudget:
    def __init__(self, limit):
        self.process = psutil.Process()
        self.initial = self.process.memory_info().rss
        self.limit = limit

    def remaining(self, stage):
        used = max(0, self.process.memory_info().rss - self.initial)
        left = self.limit - used
        if left <= 0:
            raise MemoryError(f"{stage} has no remaining memory in the {self.limit} byte build budget")
        return left

    def require(self, workspace, stage, *, retained=0):
        """Reserve room for a numerical operation and the arrays that it keeps alive."""
        available = min(self.remaining(stage), self.limit - retained)
        if workspace > available:
            raise MemoryError(f"{stage} requires approximately {workspace} additional bytes, available {available}")


def field_workspace_bytes(options, *, checkpoint_bytes=None):
    """Estimate the fresh fit or checkpoint restore before reading field arrays."""
    import math
    from netCDF4 import Dataset
    import numpy as np
    from .._metric_contract import SPLINE_FIT, SPLINE_KNOT_SNAP
    from ..evaluators._wall import parse_kisslinger
    from ..evaluators.magnetic_field_evaluator import _scalar_int

    if options.field_filter is None:
        raise ValueError("Nodal tracing requires a filtered field")
    with Dataset(options.makegrid_path, "r") as source:
        nr, nz, nphi = (_scalar_int(source, name) for name in ("ir", "jz", "kp"))
    field_cells = nr * nz * nphi
    padded_cells = (nr + 8) * (nz + 8) * nphi
    # Summed B_R, B_phi, B_Z and all three padded cubic coefficient tables, including
    # a prefiltering output while the other coefficient arrays are still live.
    field = 8 * (3 * field_cells + 4 * padded_cells)
    if checkpoint_bytes is not None:
        # Keep the original NPZ, unpacked fit and device representation in scope.
        return int(field + 3 * checkpoint_bytes)

    wall = parse_kisslinger(options.vessel_path)["RZ"]
    h, nphi = options.spline_fit
    pad = SPLINE_FIT["pad"]
    # The fit clips this radial box against the field table, which can only shrink it.
    knots_r = math.ceil((np.ptp(wall[..., 0]) + 2 * pad) / h)
    z_half = math.ceil((np.max(np.abs(wall[..., 1])) + pad) / SPLINE_KNOT_SNAP) * SPLINE_KNOT_SNAP
    knots_z = math.ceil(2 * z_half / h)
    knots = knots_r * knots_z * nphi
    gauss = knots * SPLINE_FIT["gauss"] ** 3
    # Four residual channels occupy the quadrature grid. Allow the RHS, LSMR
    # state and matvec/rmatvec temporaries to coexist with masks and indices.
    # Evaluation and transfer of a solver result can overlap its next input.
    spline = 8 * (26 * gauss + 16 * knots)
    base_map = 8 * 96 * options.base_fit[0] ** 3
    nu, ntheta, _ = options.table_grid
    filter_spec = options.field_filter
    coefficients = 3 * filter_spec.n_coefficients * nu * ntheta
    table = 8 * (5 * coefficients + 256 * filter_spec.samples_per_period * 96)
    normalization = 8 * 8 * math.prod(options.resolution)
    return int(max(field + 8 * 5 * gauss, spline, field + base_map + table + normalization))
