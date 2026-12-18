import inspect
from functools import partial
from types import SimpleNamespace

import pytest
import solvax

from drbx.fci_nodal.case import budget

GIB = 1 << 30
READ_CGROUP = budget._cgroup_headroom  # the real reader, before the fixture stubs it


@pytest.fixture
def host(monkeypatch):
    """A 64 GiB host with no cgroup, Slurm or task settings and an older SOLVAX that cannot read memory."""
    for key in ("OMPI_COMM_WORLD_LOCAL_SIZE", "SLURM_STEP_TASKS_PER_NODE", "SLURM_MEM_PER_NODE",
                "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(budget.psutil, "virtual_memory", lambda: SimpleNamespace(available=64 * GIB))
    monkeypatch.setattr(budget.psutil, "Process", lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0)))
    monkeypatch.setattr(budget, "_cgroup_headroom", lambda: iter(()))
    monkeypatch.setattr(solvax, "available_memory", lambda device=None: None, raising=False)
    return monkeypatch


def cgroup_tree(root, levels):
    """A cgroup v2 tree under ``root``: ``levels`` maps a relative path to (limit, usage) bytes."""
    deepest = max(levels, key=lambda path: path.count("/"))
    for relative, (limit, usage) in levels.items():
        folder = root / relative
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "memory.max").write_text(f"{limit}\n")
        (folder / "memory.current").write_text(f"{usage}\n")
    (root / "membership").write_text(f"0::/{deepest}\n")
    return partial(READ_CGROUP, root, root / "membership")


def test_one_task_keeps_the_whole_host(host):
    assert budget.local_tasks() == 1
    assert budget.available_budget() == 4 * (64 * GIB) // 5


@pytest.mark.parametrize("env", [{"OMPI_COMM_WORLD_LOCAL_SIZE": "4"}, {"SLURM_STEP_TASKS_PER_NODE": "4(x2),2"}])
def test_four_local_tasks_each_plan_for_a_quarter(host, env):
    for key, value in env.items():
        host.setenv(key, value)
    assert budget.local_tasks() == 4
    assert budget.available_budget() == 4 * (16 * GIB) // 5


def test_solvax_with_local_tasks_is_used_as_it_is(host):
    seen = {}

    def available_memory(device=None, *, local_tasks=1):
        seen["local_tasks"] = local_tasks
        return 10 * GIB

    host.setattr(solvax, "available_memory", available_memory)
    host.setattr(budget, "_cgroup_headroom", lambda: iter(((GIB, True),)))  # not consulted
    assert budget.available_budget(tasks=4) == 4 * (10 * GIB) // 5
    assert seen == {"local_tasks": 4}


def test_solvax_with_local_tasks_that_cannot_read_falls_back(host):
    host.setattr(solvax, "available_memory", lambda device=None, *, local_tasks=1: None)
    assert budget.available_budget(tasks=4) == 4 * (16 * GIB) // 5


def test_older_solvax_figure_is_divided_by_the_tasks(host):
    host.setattr(solvax, "available_memory", lambda device=None: 40 * GIB)
    assert budget.available_budget(tasks=4) == 4 * (10 * GIB) // 5


def test_solvax_without_available_memory_keeps_the_legacy_limits(host):
    host.delattr(solvax, "available_memory")
    host.setenv("SLURM_MEM_PER_NODE", str(12 * 1024))
    assert budget.available_budget(tasks=2) == 4 * (6 * GIB) // 5


def test_cgroup_tree_marks_task_levels_as_per_task(host, tmp_path):
    reader = cgroup_tree(tmp_path, {"job_1": (16 * GIB, 0), "job_1/step_0/task_0": (3 * GIB, GIB)})
    assert sorted(reader()) == [(2 * GIB, True), (16 * GIB, False)]
    host.setattr(budget, "_cgroup_headroom", reader)
    # The job's 16 GiB is shared by 4 tasks (4 GiB each); the task's own 2 GiB is not divided again.
    assert budget.available_budget(tasks=4) == 4 * (2 * GIB) // 5


def test_cgroup_tree_shared_job_limit_is_divided(host, tmp_path):
    host.setattr(budget, "_cgroup_headroom", cgroup_tree(tmp_path, {"job_1/step_0": (8 * GIB, 0)}))
    assert budget.available_budget(tasks=2) == 4 * (4 * GIB) // 5


def test_slurm_memory_per_cpu_with_cpus_per_task_is_per_task(host):
    host.setenv("SLURM_MEM_PER_CPU", "1024")
    host.setenv("SLURM_CPUS_PER_TASK", "3")
    host.setenv("SLURM_CPUS_ON_NODE", "12")
    assert budget.available_budget(tasks=2) == 4 * (3 * GIB) // 5  # 3 GiB per task, not halved
    host.delenv("SLURM_CPUS_PER_TASK")
    assert budget.available_budget(tasks=2) == 4 * (6 * GIB) // 5  # 12 GiB for the node, halved


def test_a_requested_budget_above_the_task_share_is_refused(host):
    with pytest.raises(MemoryError):
        budget.available_budget(40 * GIB, tasks=2)
    assert budget.available_budget(GIB, tasks=2) == GIB


MIB = 1 << 20


def nested_task_tree(root):
    """Slurm's nested layout: 2500 MiB shared by the job, 1000 MiB for task_1 under step_0/user."""
    return cgroup_tree(root, {"job": (2500 * MIB, 0), "job/step_0/user/task_1": (1000 * MIB, 0)})


@pytest.mark.parametrize("tasks, share", [(2, 1000), (4, 625)])
def test_nested_task_cgroup_through_solvax(host, tmp_path, tasks, share):
    parallel = pytest.importorskip("solvax.parallel")
    reader = getattr(parallel, "available_memory", None)
    if reader is None or not hasattr(parallel, "_CGROUP_ROOT") or "local_tasks" not in inspect.signature(reader).parameters:
        pytest.skip("this SOLVAX does not split host memory among local tasks")
    nested_task_tree(tmp_path / "cgroup")
    proc = tmp_path / "proc" / "self"
    proc.mkdir(parents=True)
    (tmp_path / "cgroup" / "membership").rename(proc / "cgroup")
    (tmp_path / "proc" / "meminfo").write_text(f"MemAvailable: {64 << 20} kB\n")
    (proc / "statm").write_text("0 0\n")
    host.setattr(parallel, "_CGROUP_ROOT", str(tmp_path / "cgroup"))
    host.setattr(parallel, "_PROC", str(tmp_path / "proc"))
    host.setattr(solvax, "available_memory", parallel.available_memory)
    assert solvax.available_memory(local_tasks=tasks) == share * MIB
    assert budget.available_budget(tasks=tasks) == 4 * (share * MIB) // 5


@pytest.mark.parametrize("tasks, share", [(2, 1000), (4, 625)])
def test_nested_task_cgroup_through_the_legacy_reader(host, tmp_path, tasks, share):
    host.setattr(budget, "_cgroup_headroom", nested_task_tree(tmp_path))
    assert budget.available_budget(tasks=tasks) == 4 * (share * MIB) // 5
