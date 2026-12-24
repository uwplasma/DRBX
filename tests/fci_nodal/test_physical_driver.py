"""Data-free checks of the physical-run deck path and the seeded blob."""

import numpy as np
import pytest

from drbx.deck import load_deck
from drbx.fci_nodal import case
from drbx.fci_nodal import deck as nodal_deck
from drbx.fci_nodal.case._physical_run import blob
from drbx.fci_nodal.options import RuntimeOptions
from tests.fci_nodal.test_owner_deck import write_deck

PHYSICAL = '[physical]\ncenter = [0.5, 0.0]\nwidth = 0.1\nsteps = 2\n'


def test_deck_sets_physics_and_starts_the_physical_run(tmp_path, monkeypatch):
    deck = write_deck(tmp_path, tables='[physics]\ntau = 2.0\nmu = 400.0\nnu = 0.01\n'
                      'chi = [1, 2, 3, 4, 5, 6]\n' + PHYSICAL)
    _, config = load_deck(deck)
    monkeypatch.setattr(nodal_deck, "_verify_publication", lambda *_: None)
    (tmp_path/"case").mkdir()
    (tmp_path/"case/case.nc").touch()
    calls = {}

    def run_physical(directory, options, *, stage_threads):
        calls.update(options)
        return {"steps": 2, "time": 1e-4}

    monkeypatch.setattr(case, "run_physical", run_physical)
    nodal_deck.run(config, lambda _: None)
    runtime = calls["runtime"]
    assert (runtime.tau, runtime.mu, runtime.nu, runtime.chi) == (2., 400., .01, (1., 2., 3., 4., 5., 6.))
    assert (runtime.rho_star, runtime.D) == (RuntimeOptions.rho_star, RuntimeOptions.D)
    assert calls["physical"]["steps"] == 2 and calls["physical"]["wall_law"] == "floating_wall"
    with pytest.raises(ValueError, match="default \\[physics\\]"):
        runtime.check_manufactured()
    RuntimeOptions().check_manufactured()


@pytest.mark.parametrize("tables, error", [
    ('[physical]\ncenter = [0.5, 0.0]\nwidth = 0.1\n', "exactly one of steps and end_time"),
    (PHYSICAL + 'end_time = 1.0\n', "exactly one of steps and end_time"),
    (PHYSICAL.replace("steps = 2", "steps = 0"), "must be positive"),
    (PHYSICAL + 'amplitude = [-1.0, 0.0, 0.0]\n', "must stay positive"),
    (PHYSICAL + 'wall_law = "sheath"\n', "wall_law"),
    ('[physics]\nmu = 0.0\n', "must be positive"),
    ('[physics]\nchi = [1.0, 2.0]\n', "six nonnegative entries"),
    ('[physics]\nchi = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]\n' + PHYSICAL, "one of the first five"),
])
def test_deck_rejects_invalid_physical_settings(tmp_path, tables, error):
    with pytest.raises(ValueError, match=error):
        nodal_deck.resolve_case_options(load_deck(write_deck(tmp_path, tables=tables))[1])


def test_blob_is_a_gaussian_on_the_logical_disk():
    u, theta = np.meshgrid(np.linspace(0, 1, 41), np.linspace(-np.pi, np.pi, 72, endpoint=False))
    coords = np.stack((u.ravel(), theta.ravel()), -1)
    physical = dict(center=(.5, 0.), width=.1, amplitude=(.5, .2, 0.), background=(1., 2., 3.))
    state = np.asarray(blob(coords, physical))
    x, y = coords[:, 0]*np.cos(coords[:, 1]), coords[:, 0]*np.sin(coords[:, 1])
    expected = np.exp(-((x - .5)**2 + y**2)/.01)
    np.testing.assert_allclose(state[:, :3], [1., 2., 3.] + np.outer(expected, [.5, .2, 0.]), rtol=0, atol=1e-6)
    assert state.shape == (len(coords), 6) and not state[:, 3:].any()


def test_saved_step_restores_the_owner_state_bit_for_bit(tmp_path):
    import jax
    from types import SimpleNamespace
    from jax.sharding import Mesh

    from drbx.fci_nodal.case._physical_run import load_step, save_step
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    nodes = LocalLayout(5, 6, 1, {0: np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)})
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("records",))
    resolution = SimpleNamespace(q=SimpleNamespace(nodes=nodes, mesh=mesh))
    neutral = np.array([1., 1., 1., 0., 0., 0.])
    state = nodes.put({0: np.random.default_rng(0).random((5, 6))}, mesh, neutral)
    folder = tmp_path/"history"/"step-00000007"
    save_step(folder, resolution, state, step=7, time=.1 + .2)
    assert sorted(p.name for p in folder.parent.iterdir()) == ["step-00000007"]
    restored, time, step = load_step(folder, resolution, neutral)
    assert (time, step) == (.1 + .2, 7)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(state))
    from drbx.fci_nodal.options import CONDUCTING_WALL

    projected, _, _ = load_step(folder, resolution, neutral, wall_law=CONDUCTING_WALL, project=lambda x: x + 1.)
    np.testing.assert_array_equal(projected, state + 1.)
    save_step(folder, resolution, state, step=7, time=.3, wall_law=CONDUCTING_WALL)
    restored, _, _ = load_step(folder, resolution, neutral, wall_law=CONDUCTING_WALL, project=lambda x: x + 1.)
    np.testing.assert_array_equal(restored, state)



@pytest.mark.parametrize("text", [
    '{"step": 7, "time": NaN}', '{"step": 7, "time": Infinity}', '{"step": 7, "time": -1.0}',
    '{"step": 7, "time": "0.3"}', '{"step": 7, "time": null}', '{"step": 7}', '{"step": -1, "time": 0.3}',
    '{"step": 7.0, "time": 0.3}', '{"step": true, "time": 0.3}', '{"step": "7", "time": 0.3}', '[0.3, 7]',
    '{"step": 7, "time": 1' + '0' * 400 + '}',
])
def test_restart_rejects_invalid_saved_time_and_step(tmp_path, text):
    import jax
    from types import SimpleNamespace
    from jax.sharding import Mesh

    from drbx.fci_nodal.case._physical_run import load_step, save_step
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    nodes = LocalLayout(5, 6, 1, {0: np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)})
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("records",))
    resolution = SimpleNamespace(q=SimpleNamespace(nodes=nodes, mesh=mesh))
    neutral = np.array([1., 1., 1., 0., 0., 0.])
    folder = tmp_path/"step-00000007"
    save_step(folder, resolution, nodes.put({0: np.ones((5, 6))}, mesh, neutral), step=7, time=.3)
    (folder/"step.json").write_text(text)
    with pytest.raises(ValueError, match="finite time >= 0 and an integer step >= 0"):
        load_step(folder, resolution, neutral)

@pytest.mark.parametrize("extra, error", [
    ("history_every = 0\n", "history_every must be positive"),
    ('restart = "missing"\n', "restart needs a saved history step"),
])
def test_deck_rejects_invalid_history_settings(tmp_path, extra, error):
    with pytest.raises(ValueError, match=error):
        load_deck(write_deck(tmp_path, tables=PHYSICAL + extra))


@pytest.mark.parametrize("dt, expected", [
    (1., [.5]),
    (.2, [.2, .2, .1]),
    (.125, [.125] * 4),
])
def test_restart_uses_remaining_time_and_current_step_bound(tmp_path, monkeypatch, dt, expected):
    from types import SimpleNamespace

    from drbx.fci_nodal.case import _physical_run as driver
    from drbx.fci_nodal.drb import owner_operator

    state = np.ones((1, 6))
    resolution = SimpleNamespace(plan=SimpleNamespace(wall_ops=SimpleNamespace(H=np.ones(1))),
                                 node_active=np.ones(1, dtype=bool))
    intervals = []

    def step(rhs, u, t, h, **kwargs):
        intervals.append(h)
        return u, (), None

    monkeypatch.setattr(driver, "setup", lambda *_: (resolution, None, None, None, None, state))
    monkeypatch.setattr(driver, "load_step", lambda *args, **kwargs: (state, .5, 3))
    monkeypatch.setattr(driver, "_write_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(owner_operator, "owner_timestep", lambda _: ({}, dt))
    monkeypatch.setattr(owner_operator, "owner_step", step)
    physical = dict(steps=None, end_time=1., wall_law="floating_wall", background=[1.] * 3, restart=tmp_path)
    driver.run(dict(physical=physical), tmp_path, {})
    result = driver.read_json(tmp_path / "result.json")
    np.testing.assert_allclose(intervals, expected)
    assert result["time"] == 1. and result["steps"] == 3 + len(expected)
    assert result["start_step"] == 3 and result["start_time"] == .5
    assert len(result["particles"]) == len(expected) + 1
    for steps, end in [(3, None), (None, .5)]:
        driver.run(dict(physical=dict(physical, steps=steps, end_time=end)), tmp_path, {})
        assert driver.read_json(tmp_path / "result.json")["step_seconds"] == []
    with pytest.raises(ValueError, match="finite"):
        driver.run(dict(physical=dict(physical, end_time=np.inf)), tmp_path, {})
    for steps, end in [(2, None), (None, .25)]:
        with pytest.raises(ValueError, match="before"):
            driver.run(dict(physical=dict(physical, steps=steps, end_time=end)), tmp_path, {})


def test_only_disabled_diffusion_is_null_in_json():
    from types import SimpleNamespace

    from drbx.fci_nodal.case._physical_run import _bound_record

    bound = dict(bounds_n_Te_Ti=[np.inf, .1, np.nan], bounds_Vi_Ve=[np.inf, np.inf])
    record = _bound_record(bound, SimpleNamespace(chi=[0, 1, 0, 1, 0, .06]))
    assert record["bounds_n_Te_Ti"][:2] == [None, .1]
    assert np.isnan(record["bounds_n_Te_Ti"][2])
    assert record["bounds_Vi_Ve"] == [np.inf, None]


def test_save_step_preserves_previous_checkpoint_on_write_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import jax
    from jax.sharding import Mesh

    from drbx.fci_nodal.case import _physical_run as driver
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    nodes = LocalLayout(5, 6, 1, {0: np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)})
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("records",))
    resolution = SimpleNamespace(q=SimpleNamespace(nodes=nodes, mesh=mesh))
    neutral = np.array([1., 1., 1., 0., 0., 0.])
    first = nodes.put({0: np.full((5, 6), 2.0)}, mesh, neutral)
    second = nodes.put({0: np.full((5, 6), 9.0)}, mesh, neutral)
    folder = tmp_path / "history" / "step-00000007"
    driver.save_step(folder, resolution, first, step=7, time=.25, case_id="case-a")

    def fail_write(*args, **kwargs):
        raise OSError("simulated scratch write failure")

    for attr in ("_write_rows", "write_json"):
        with monkeypatch.context() as mp:
            mp.setattr(driver, attr, fail_write)
            with pytest.raises(OSError, match="simulated scratch write failure"):
                driver.save_step(folder, resolution, second, step=7, time=.5, case_id="case-a")
        assert sorted(p.name for p in folder.parent.iterdir()) == ["step-00000007"]
        restored, time, step = driver.load_step(folder, resolution, neutral, case_id="case-a")
        assert (time, step) == (.25, 7)
        np.testing.assert_array_equal(np.asarray(restored), np.asarray(first))

    # A subsequent successful rewrite replaces the checkpoint cleanly with no leftover temp dirs.
    driver.save_step(folder, resolution, second, step=7, time=.5, case_id="case-a")
    assert sorted(p.name for p in folder.parent.iterdir()) == ["step-00000007"]
    restored, time, step = driver.load_step(folder, resolution, neutral, case_id="case-a")
    assert (time, step) == (.5, 7)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(second))

    # If a prior process died between folder->old and pending->folder, the next save restores old first.
    old = folder.with_name("." + folder.name + ".old")
    folder.rename(old)
    with monkeypatch.context() as mp:
        mp.setattr(driver, "_write_rows", fail_write)
        with pytest.raises(OSError, match="simulated scratch write failure"):
            driver.save_step(folder, resolution, first, step=7, time=.75, case_id="case-a")
    assert sorted(p.name for p in folder.parent.iterdir()) == ["step-00000007"]
    restored, time, step = driver.load_step(folder, resolution, neutral, case_id="case-a")
    assert (time, step) == (.5, 7)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(second))


def test_load_step_enforces_case_id(tmp_path):
    from types import SimpleNamespace

    import jax
    from jax.sharding import Mesh

    from drbx.fci_nodal.case._physical_run import load_step, read_json, save_step
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    nodes = LocalLayout(5, 6, 1, {0: np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)})
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("records",))
    resolution = SimpleNamespace(q=SimpleNamespace(nodes=nodes, mesh=mesh))
    neutral = np.array([1., 1., 1., 0., 0., 0.])
    state = nodes.put({0: np.ones((5, 6))}, mesh, neutral)
    folder = tmp_path / "history" / "step-00000003"
    save_step(folder, resolution, state, step=3, time=.1, case_id="case-alpha")
    assert read_json(folder / "step.json")["case_id"] == "case-alpha"
    restored, time, step = load_step(folder, resolution, neutral, case_id="case-alpha")
    assert (time, step) == (.1, 3)
    np.testing.assert_array_equal(np.asarray(restored), np.asarray(state))
    with pytest.raises(ValueError, match="saved for case 'case-alpha', not 'case-beta'"):
        load_step(folder, resolution, neutral, case_id="case-beta")

    legacy = tmp_path / "history" / "step-00000004"
    save_step(legacy, resolution, state, step=4, time=.2)
    assert read_json(legacy / "step.json")["case_id"] is None
    with pytest.raises(ValueError, match="saved for case None, not 'case-alpha'"):
        load_step(legacy, resolution, neutral, case_id="case-alpha")


def test_run_threads_case_id_to_save_and_load(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from drbx.fci_nodal.case import _physical_run as driver
    from drbx.fci_nodal.drb import owner_operator

    state = np.ones((1, 6))
    resolution = SimpleNamespace(
        plan=SimpleNamespace(wall_ops=SimpleNamespace(H=np.ones(1))),
        node_active=np.ones(1, dtype=bool),
    )
    seen = {}

    def fake_load(*args, **kwargs):
        seen["load_case_id"] = kwargs.get("case_id")
        return state, .0, 0

    def fake_save(*args, **kwargs):
        seen["save_case_id"] = kwargs.get("case_id")

    monkeypatch.setattr(driver, "setup", lambda *_: (resolution, None, None, None, None, state))
    monkeypatch.setattr(driver, "load_step", fake_load)
    monkeypatch.setattr(driver, "save_step", fake_save)
    monkeypatch.setattr(driver, "_write_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(owner_operator, "owner_timestep", lambda _: ({}, .5))
    monkeypatch.setattr(owner_operator, "owner_step", lambda rhs, u, t, h, **kw: (u, (), None))
    physical = {
        "steps": 1,
        "end_time": None,
        "wall_law": "floating_wall",
        "background": [1.] * 3,
        "history_every": 1,
        "restart": tmp_path,
    }
    driver.run({"physical": physical}, tmp_path, {"case_id": "sha256-test-case"})
    assert seen == {"load_case_id": "sha256-test-case", "save_case_id": "sha256-test-case"}


def test_end_time_step_count_avoids_sliver_step(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from drbx.fci_nodal.case import _physical_run as driver
    from drbx.fci_nodal.drb import owner_operator

    state = np.ones((1, 6))
    resolution = SimpleNamespace(plan=SimpleNamespace(wall_ops=SimpleNamespace(H=np.ones(1))),
                                 node_active=np.ones(1, dtype=bool))
    monkeypatch.setattr(driver, "setup", lambda *_: (resolution, None, None, None, None, state))
    monkeypatch.setattr(driver, "_write_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(owner_operator, "owner_step", lambda rhs, u, t, h, **kw: (u, (), None))
    # 1e-3 summed 10000 times in float64 undershoots 10.0 by 1.03e-13 (> 1e-12 * dt); 0.9 / 0.3 > 3.
    for dt, end, expected_steps in [(0.3, 0.9, 3), (1e-3, 10.0, 10000)]:
        seen_h = []
        monkeypatch.setattr(owner_operator, "owner_timestep", lambda _, d=dt: ({}, d))
        monkeypatch.setattr(owner_operator, "owner_step",
                            lambda rhs, u, t, h, seen=seen_h, **kw: (seen.append(h) or u, (), None))
        physical = dict(steps=None, end_time=end, wall_law="floating_wall", background=[1.] * 3, restart=None)
        driver.run(dict(physical=physical), tmp_path, {})
        result = driver.read_json(tmp_path / "result.json")
        assert result["steps"] == expected_steps
        assert result["time"] == end
        assert len(seen_h) == expected_steps
        np.testing.assert_allclose(seen_h, dt, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("bad_state", [
    np.ones((5, 5)),
    np.ones((4, 6)),
    np.ones((5, 6), dtype=np.complex128),
    np.ones((5, 6), dtype=np.int64),
    np.array([[np.nan] + [1.] * 5] * 5),
    np.array([[np.inf] + [1.] * 5] * 5),
])
def test_restart_rejects_bad_state_shape_or_nonfinite_even_at_endpoint(tmp_path, monkeypatch, bad_state):
    from types import SimpleNamespace

    import jax
    from jax.sharding import Mesh

    from drbx.fci_nodal.case import _physical_run as driver
    from drbx.fci_nodal.drb import owner_operator
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    nodes = LocalLayout(5, 6, 1, {0: np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)})
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("records",))
    resolution = SimpleNamespace(q=SimpleNamespace(nodes=nodes, mesh=mesh),
                                 plan=SimpleNamespace(wall_ops=SimpleNamespace(H=np.ones(6))),
                                 node_active=np.array([True] * 5 + [False]))
    neutral = np.array([1., 1., 1., 0., 0., 0.])
    state = nodes.put({0: np.ones((5, 6))}, mesh, neutral)
    folder = tmp_path / "history" / "step-00000003"
    driver.save_step(folder, resolution, state, step=3, time=.5, wall_law="floating_wall", case_id="case-a")
    np.save(folder / "owner0000" / "nodal_state.npy", bad_state)

    with pytest.raises(ValueError, match="finite float with shape \\(5, 6\\)"):
        driver.load_step(folder, resolution, neutral, wall_law="floating_wall", case_id="case-a")

    monkeypatch.setattr(driver, "setup", lambda *_: (resolution, None, None, None, None, state))
    monkeypatch.setattr(driver, "_write_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(owner_operator, "owner_timestep", lambda _: ({}, .1))
    physical = dict(steps=3, end_time=None, wall_law="floating_wall", background=[1.] * 3, restart=str(folder))
    with pytest.raises(ValueError, match="finite float with shape \\(5, 6\\)"):
        driver.run(dict(physical=physical), tmp_path / "out", {"case_id": "case-a"})


def test_fixed_steps_restart_matches_uninterrupted_time_bit_for_bit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import jax
    from jax.sharding import Mesh

    from drbx.fci_nodal.case import _physical_run as driver
    from drbx.fci_nodal.drb import owner_operator
    from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout

    nodes = LocalLayout(5, 6, 1, {0: np.array([0, 1, 2, 3, 4, -1], dtype=np.int32)})
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]), ("records",))
    resolution = SimpleNamespace(q=SimpleNamespace(nodes=nodes, mesh=mesh),
                                 plan=SimpleNamespace(wall_ops=SimpleNamespace(H=np.ones(6))),
                                 node_active=np.array([True] * 5 + [False]))
    neutral = np.array([1., 1., 1., 0., 0., 0.])
    state = nodes.put({0: np.ones((5, 6))}, mesh, neutral)
    monkeypatch.setattr(driver, "setup", lambda *_: (resolution, None, None, None, None, state))
    monkeypatch.setattr(owner_operator, "owner_timestep", lambda _: ({}, 0.1))
    monkeypatch.setattr(owner_operator, "owner_step", lambda rhs, u, t, h, **kw: (u, (), None))

    # 5 + 2 steps at dt = 0.1: start_time + k*dt gives 0.7 while uninterrupted t += dt gives 0.7000000000000001.
    full = tmp_path / "full"
    full.mkdir()
    driver.run(dict(physical=dict(steps=7, end_time=None, wall_law="floating_wall",
                                  background=[1.] * 3, history_every=5, restart=None)), full, {"case_id": "c1"})
    part = tmp_path / "part"
    part.mkdir()
    driver.run(dict(physical=dict(steps=7, end_time=None, wall_law="floating_wall",
                                  background=[1.] * 3, restart=str(full / "history" / "step-00000005"))),
               part, {"case_id": "c1"})
    assert driver.read_json(part / "result.json")["time"] == driver.read_json(full / "result.json")["time"]
