"""Build a nodal case on an analytic device and advance the manufactured solution."""

import json

import numpy as np
import pytest

from drbx.cli import main
from drbx.fci_nodal.drb import endpoint
from drbx.fci_nodal.drb.owner_load import load_case_resolution
from drbx.fci_nodal.case.storage import CaseReader
from drbx.fci_nodal.options import RuntimeOptions
from drbx.fci_nodal.operators.parallel.case_sparse import path, read_csr
from tests.fci_nodal.support.synthetic_device import write_device

pytestmark = pytest.mark.synthetic_case

# Coarse metric fits keep the cold build to minutes; field_periods = 8 leaves two source planes.
DECK = """
[model]
backend = "fci_nodal"

[fci_nodal]
case_dir = "case"
resolution = 16
symmetry = "nfp"
field_periods = 8

[geometry]
makegrid_path = "mgrid_synthetic.nc"
vessel_path = "vessel_synthetic.txt"
makegrid_currents = [1.0]
rings = 3
resolution = [16, 16, 16]
base_fit = [16, 5, 4, 3]
spline_fit = [0.02, 24]

[field_filter]
max_harmonic_per_period = 2
samples_per_period = 16
table_grid = [33, 32, 1.02]

[mms]
stop_after_first = true
"""


@pytest.fixture(scope="module")
def device_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_device")
    write_device(root)
    deck = root / "deck.toml"
    deck.write_text(DECK)
    assert main(["build", str(deck)]) == 0
    assert main(["run", str(deck)]) == 0
    return root / "case", deck


@pytest.fixture(scope="module")
def parallel_operators(device_case):
    case, _ = device_case
    with CaseReader(case / "case.nc") as reader:
        H = reader.read(path(0, "mass/parallel"))
        ops = {key: read_csr(reader, f"parallel/nodal/{key}", 0, H.size) for key in ("C", "CT")}
    return ops


# Hp RMS errors at the first target, t = 6.9e-4 (40 SSPRK3 steps), measured on a fresh CPU build;
# each bound is 1.1x its value.
MEASURED = {"all": dict(n=2.061e-3, Te=1.809e-2, Ti=1.646e-3, Vi=4.755e-2, w=4.920e-1),
            "wall_touch": dict(Te=1.220e-2, Ti=1.623e-3, Vi=5.954e-2, w=5.224e-1, Omega=6.047e-4)}


def test_manufactured_run_error_stays_at_its_measured_level(device_case):
    (report,) = (device_case[0] / "mms_run").glob("*/mms_errors.json")
    errors = json.loads(report.read_text())
    (target,) = errors["targets"]
    assert target["steps"] == errors["steps"] > 1 and errors["regions"]["wall_touch"] > 0
    rms = {region: {row["field"]: row["absolute_Hp_RMS"] for row in target["rows"] if row["region"] == region}
           for region in ("all", "wall_touch")}
    assert all(np.isfinite(value) for row in rms.values() for value in row.values()), json.dumps(rms)
    assert all(rms[region][field] <= 1.1 * value for region, row in MEASURED.items()
               for field, value in row.items()), json.dumps(rms)


def test_parallel_transpose_is_stored_transpose(parallel_operators):
    # The assembled C and CT use separate routes; the parallel adjoint pair needs CT = C^T.
    ops = parallel_operators
    difference = abs(ops["CT"] - ops["C"].T)
    assert difference.max() <= 1e-13 * abs(ops["C"]).max()


def test_endpoint_density_rate_balances_the_wall_electron_flux(device_case):
    # dn = -(R^T (w eh) - G^T fe) / Hp with R 1 = 1 and G 1 = 0, so sum(Hp dn) = -sum(w eh): the
    # density lost from the volume is the signed outward electron flux through the wall sites.
    case, _ = device_case
    runtime = RuntimeOptions(resolution=16, symmetry="nfp", field_periods=8)
    with CaseReader(case / "case.nc") as reader:
        resolution = load_case_resolution(reader, runtime)
    port, hp = resolution.plan.endpoint, resolution.plan.wall_ops.H
    nodes, sites = np.asarray(resolution.node_active), port["weight"].shape[0]
    assert np.count_nonzero(np.asarray(port["weight"])) > 0
    rng = np.random.default_rng(3)

    def state(size):
        n, te, ti = rng.uniform(.5, 1.5, (3, size))
        return np.column_stack((n, te, ti, *rng.standard_normal((3, size))))

    U, hit = state(hp.shape[0]), state(sites)
    psi, current = rng.standard_normal(hp.shape[0]), rng.standard_normal(sites)
    rate = endpoint.transport(port, U, hit, current, psi, hp, 1., 1., 1836.)
    dn = np.where(nodes, np.asarray(rate[:, 0]), 0.)
    weight, outward = np.asarray(port["weight"]), hit[:, 0] * hit[:, 4]
    total, flux = np.asarray(hp) @ dn, weight @ outward
    # Both sides are sums of products bounded by scale, so the gap is roundoff: 256 ulp of scale.
    # The generated case shows a gap of 0.12 ulp of scale.
    scale = abs(weight) @ abs(outward) + abs(np.asarray(hp) * dn).sum()
    assert abs(total + flux) <= 256 * np.finfo(float).eps * scale, (total, flux, scale)


def test_published_case_is_deterministic(device_case):
    case, deck = device_case
    with CaseReader(case / "case.nc") as reader:
        before = reader.case_id
    assert main(["build", str(deck)]) == 0
    assert main(["build", str(deck), "--verify-only"]) == 0
    with CaseReader(case / "case.nc") as reader:
        assert reader.case_id == before


def test_saved_wall_rows_give_the_replayed_owner_hits(device_case, tmp_path, monkeypatch):
    from drbx.deck import load_deck
    from drbx.fci_nodal.case import _wall_rows
    from drbx.fci_nodal.case.reference import mms_reference
    from drbx.fci_nodal.deck import resolve_case_options

    case, deck = device_case
    options = resolve_case_options(load_deck(deck)[1])
    saved = case / "tracing" / _wall_rows.FILE
    assert saved.is_file()  # written by the build
    with CaseReader(case / "case.nc") as reader:
        owners = tuple(range(reader.metadata["owners"]))

    def hits(owner_ids):
        lookup = mms_reference(options, case, owner_ids)[3]
        return {owner: lookup(owner) for owner in owner_ids}

    from drbx.fci_nodal.case import reference

    replay = reference.build_polygon

    def no_replay(*args, **kwargs):
        raise AssertionError("the saved rows were rejected")

    monkeypatch.setattr(reference, "build_polygon", no_replay)
    loaded = hits(owners)  # from the file the build wrote, without replaying
    replays = []

    def counted(*args, **kwargs):
        replays.append(1)
        return replay(*args, **kwargs)

    monkeypatch.setattr(reference, "build_polygon", counted)
    from dataclasses import replace

    other = replace(options, build_devices=options.build_devices + 1)
    lookup = mms_reference(other, case, owners)[3]  # the rows depend on the build's device count: replay
    assert replays == [1]
    other_hits = {owner: lookup(owner) for owner in owners}
    monkeypatch.setattr(reference, "build_polygon", replay)
    saved.rename(tmp_path / "kept.npz")  # no file: the run replays the trace and writes it again
    replayed = hits(owners)
    assert saved.is_file()
    np.savez(saved, key=np.asarray("built from other inputs"), rows=np.zeros((1, 1)))
    after_stale = hits(owners)
    saved.unlink()  # a read-only case built before the rows were saved: replay, warn, do not fail
    saved.parent.chmod(0o500)
    try:
        with pytest.warns(RuntimeWarning, match="later runs will replay"):
            read_only = hits(owners)
    finally:
        saved.parent.chmod(0o700)
    assert not saved.exists()
    for owner in owners:
        for other in (other_hits, replayed, after_stale, read_only, hits((owner,))):
            assert all(a.dtype == b.dtype and a.tobytes() == b.tobytes() for a, b in zip(loaded[owner], other[owner]))
