from types import SimpleNamespace

import pytest
import solvax

from drbx.fci_nodal.case import budget

GIB = 1 << 30


@pytest.fixture
def host(monkeypatch):
    """A 64 GiB host with no cgroup, Slurm or task settings, and SOLVAX reading unavailable."""
    for key in ("OMPI_COMM_WORLD_LOCAL_SIZE", "SLURM_STEP_TASKS_PER_NODE", "SLURM_MEM_PER_NODE",
                "SLURM_MEM_PER_CPU", "SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(budget.psutil, "virtual_memory", lambda: SimpleNamespace(available=64 * GIB))
    monkeypatch.setattr(budget, "_cgroup_headroom", lambda: iter(()))
    monkeypatch.setattr(solvax, "available_memory", lambda device=None: None)
    monkeypatch.setattr(budget.psutil, "Process", lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=0)))
    return monkeypatch


def test_one_task_keeps_the_whole_host(host):
    assert budget.local_tasks() == 1
    assert budget.available_budget() == 4 * (64 * GIB) // 5


@pytest.mark.parametrize("env", [{"OMPI_COMM_WORLD_LOCAL_SIZE": "4"}, {"SLURM_STEP_TASKS_PER_NODE": "4(x2),2"}])
def test_four_local_tasks_each_plan_for_a_quarter(host, env):
    for key, value in env.items():
        host.setenv(key, value)
    assert budget.local_tasks() == 4
    assert budget.available_budget() == 4 * (16 * GIB) // 5


def test_solvax_with_local_tasks_keyword_is_used(host):
    seen = {}

    def available_memory(device=None, *, local_tasks=1):
        seen["local_tasks"] = local_tasks
        return 10 * GIB

    host.setattr(solvax, "available_memory", available_memory)
    assert budget.available_budget(tasks=4) == 4 * (10 * GIB) // 5
    assert seen == {"local_tasks": 4}


def test_older_solvax_figure_is_divided_by_the_tasks(host):
    host.setattr(solvax, "available_memory", lambda device=None: 40 * GIB)
    assert budget.available_budget(tasks=4) == 4 * (10 * GIB) // 5


def test_shared_cgroup_limit_is_divided_among_the_tasks(host):
    host.setattr(budget, "_cgroup_headroom", lambda: iter(((8 * GIB, False),)))
    assert budget.available_budget(tasks=2) == 4 * (4 * GIB) // 5


def test_per_task_cgroup_limit_is_not_divided_again(host):
    host.setattr(budget, "_cgroup_headroom", lambda: iter(((3 * GIB, True),)))
    assert budget.available_budget(tasks=4) == 4 * (3 * GIB) // 5
    # A shared figure smaller than the per-task cap once divided still governs.
    host.setattr(budget, "_cgroup_headroom", lambda: iter(((3 * GIB, True), (8 * GIB, False))))
    assert budget.available_budget(tasks=4) == 4 * (2 * GIB) // 5


def test_slurm_memory_per_node_is_shared(host):
    host.setenv("SLURM_MEM_PER_NODE", str(12 * 1024))
    assert budget.available_budget(tasks=2) == 4 * (6 * GIB) // 5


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
