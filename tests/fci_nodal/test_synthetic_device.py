"""Build a nodal case on an analytic device and advance the manufactured solution."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from drbx.cli import main
from drbx.deck import load_deck
from drbx.fci_nodal.case._receipts import receipt_products, stage_receipt
from drbx.fci_nodal.case.case import _execute, _settings
from drbx.fci_nodal.deck import resolve_case_options
from drbx.fci_nodal.operators.parallel.linear_ops import lift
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

[parallel]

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
    return root, deck


def _csr(folder, n):
    data = np.fromfile(folder / "data.bin", np.float64)
    indices = np.fromfile(folder / "indices.bin", np.int32)
    indptr = np.fromfile(folder / "indptr.bin", np.int64)
    return sparse.csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, n))


@pytest.fixture(scope="module")
def parallel_operators(device_case):
    # The one-owner raw export of application.py: CSR rows with global columns, H and wall data.
    case = device_case[0] / "case"
    owner = receipt_products(stage_receipt(case, "owner_inputs")[0])["owner_parallel"].parent / "raw_00000"
    H = np.load(owner / "H.npy")
    ops = {key: _csr(owner / key, H.size) for key in ("C", "CT", "D", "Rwall")}
    wall = dict(H=H, RT=ops["Rwall"].T.tocsr(), mu=np.load(owner / "mu_wall.npy"), sg=np.load(owner / "sg.npy"))
    return wall, ops


# Hp RMS errors at the first target, t = 6.9e-4 (37 SSPRK3 steps), measured on CI. They agree to 1e-11
# between jax 0.6.2 and 0.12.1, so each bound is 1.1x its value; on the axisymmetric field, halving,
# dropping or negating the wall lift raised the n error by 15-100%.
MEASURED = {"all": dict(n=1.515e-3, Te=1.816e-2, Ti=1.421e-3, Vi=4.581e-2, w=6.525e-1),
            "wall_touch": dict(Te=1.235e-2, Ti=1.217e-3, Vi=5.727e-2, w=7.008e-1, Omega=3.054e-4)}


def test_manufactured_run_error_stays_at_its_measured_level(device_case):
    products = receipt_products(stage_receipt(device_case[0] / "case", "mms_run")[0])
    errors = json.loads(products["mms_errors"].read_text())
    (target,) = errors["targets"]
    assert target["steps"] == errors["steps"] > 1 and errors["regions"]["wall_touch"] > 0
    rms = {region: {row["field"]: row["absolute_Hp_RMS"] for row in target["rows"] if row["region"] == region}
           for region in ("all", "wall_touch")}
    assert all(np.isfinite(value) for row in rms.values() for value in row.values()), json.dumps(rms)
    assert all(rms[region][field] <= 1.1 * value for region, row in MEASURED.items()
               for field, value in row.items()), json.dumps(rms)


def test_parallel_transpose_is_stored_transpose(parallel_operators):
    # application.py stores C and CT from separate routes; D = -H^-1 CT, so the adjointness
    # <G a, b>_H = -<a, D b>_H holds exactly when CT == C^T.
    _, ops = parallel_operators
    difference = abs(ops["CT"] - ops["C"].T)
    assert difference.max() <= 1e-13 * abs(ops["C"]).max()


def test_parallel_divergence_with_wall_lift_conserves_mass(parallel_operators):
    # D(a, aw) = D a + lift(aw) (linear_ops.corrected_center_wall_band). With C 1 = 0 and R 1 = 1, the
    # H-weighted total is the wall flux sum(mu sg aw). Catches row-sum errors in C or R and a wrong lift.
    wall, ops = parallel_operators
    rng = np.random.default_rng(1)
    a, aw = rng.standard_normal(wall["H"].size), rng.standard_normal(wall["mu"].size)
    total = wall["H"] @ (ops["D"] @ a + lift(wall, aw[:, None])[:, 0])
    flux = (wall["mu"] * wall["sg"]) @ aw
    scale = wall["H"] @ (abs(ops["D"]) @ abs(a)) + abs(wall["mu"] * wall["sg"]) @ abs(aw)
    row_sums = abs(ops["Rwall"] @ np.ones(wall["H"].size) - 1).max()
    assert abs(total - flux) <= 1e-12 * scale, (total, flux, scale, row_sums)


def test_build_stages_are_deterministic(device_case, tmp_path):
    # Rebuild the metric, table and both operator stages and compare every array with the case.
    # Q reads the case's own polygon and geometry products; P reads the rebuilt metric and table.
    root, deck = device_case
    case = root / "case"
    options = resolve_case_options(load_deck(deck, {})[1])
    built = {name: receipt_products(stage_receipt(case, name)[0])
             for name in ("metric", "field_table", "polygon", "geometry", "parallel_operators",
                          "perpendicular_operators")}
    case_inputs = {role: path for name in ("metric", "field_table", "polygon", "geometry")
                   for role, path in built[name].items()}
    inputs = {}
    for name, payload, sources in (
        ("metric", options.metric, inputs),
        ("field_table", options.metric, inputs),
        ("parallel_operators", replace(options.parallel, owners=1), case_inputs),
        ("perpendicular_operators", (replace(options.perpendicular, map_periods=8, covered_periods=8), 1), inputs),
    ):
        out = tmp_path / name
        out.mkdir()
        products, *_ = _execute(name, payload, out, dict(sources), _settings(name))
        inputs.update(products)
        for role, path in products.items():
            _assert_same_arrays(Path(built[name][role]), Path(path))


def _assert_same_arrays(first, second):
    if first.is_dir():
        names = sorted(p.relative_to(first) for p in first.rglob("*") if p.suffix in (".npy", ".npz"))
        assert names == sorted(p.relative_to(second) for p in second.rglob("*") if p.suffix in (".npy", ".npz"))
        for name in names:
            _assert_same_arrays(first / name, second / name)
    elif first.suffix == ".npy":
        assert _same(np.load(first), np.load(second)), first
    elif first.suffix == ".npz":  # JSON products are run records: pid, seconds, peak RSS
        with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
            assert sorted(a.files) == sorted(b.files)
            for key in a.files:
                assert _same(a[key], b[key]), (first, key)


def _same(a, b):
    if a.dtype.kind == "U" and a.ndim == 0 and a.item().startswith("{"):
        return _without_timing(json.loads(a.item())) == _without_timing(json.loads(b.item()))
    return np.array_equal(a, b)


def _without_timing(value):
    # The spline fit diagnostics record wall-clock seconds, so metric cache bytes differ between
    # builds; the field-table identity arm_sha256 hashes those bytes (field_table.py) and is
    # copied into the table and the perpendicular bundle metadata.
    if isinstance(value, dict):
        return {key: _without_timing(item) for key, item in value.items() if key not in ("seconds", "arm_sha256")}
    return value
