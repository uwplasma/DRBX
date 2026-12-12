from types import SimpleNamespace

from drbx.fci_braginskii.run import HsxBlobConfig, sharded_solver_notices


def test_one_shard_is_silent():
    assert sharded_solver_notices((1, 1, 1), HsxBlobConfig()) == []


def test_several_shards_name_both_changes_with_the_defaults():
    lines = sharded_solver_notices((1, 1, 4), HsxBlobConfig())
    assert len(lines) == 2
    assert "4 shards: gmres_preconditioner 'auto' is line-u" in lines[0]
    assert "implicit current-phi pair is applied matrix-free" in lines[1]


def test_pinned_choices_need_no_notice():
    pinned = SimpleNamespace(gmres_preconditioner="line-u", implicit_current_phi_pair=False)
    assert sharded_solver_notices((1, 1, 2), pinned) == []
