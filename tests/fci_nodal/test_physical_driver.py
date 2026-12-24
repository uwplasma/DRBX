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


def test_only_disabled_diffusion_is_null_in_json():
    from types import SimpleNamespace

    from drbx.fci_nodal.case._physical_run import _bound_record

    bound = dict(bounds_n_Te_Ti=[np.inf, .1, np.nan], bounds_Vi_Ve=[np.inf, np.inf])
    record = _bound_record(bound, SimpleNamespace(chi=[0, 1, 0, 1, 0, .06]))
    assert record["bounds_n_Te_Ti"][:2] == [None, .1]
    assert np.isnan(record["bounds_n_Te_Ti"][2])
    assert record["bounds_Vi_Ve"] == [np.inf, None]
