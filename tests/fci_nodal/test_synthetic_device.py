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
    main(["run", str(deck)])
    return root, deck


def _csr(folder, n):
    data = np.fromfile(folder / "data.bin", np.float64)
    indices = np.fromfile(folder / "indices.bin", np.int32)
    indptr = np.fromfile(folder / "indptr.bin", np.int64)
    return sparse.csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, n))


@pytest.fixture(scope="module")
def parallel_operators(device_case):
    case = device_case[0] / "case"
    owner = receipt_products(stage_receipt(case, "owner_inputs")[0])["owner_parallel"].parent / "raw_00000"
    H = np.load(owner / "H.npy")
    ops = {key: _csr(owner / key, H.size) for key in ("C", "CT", "G", "D")}
    return H, ops


def test_manufactured_run_advances_with_finite_bounded_error(device_case):
    products = receipt_products(stage_receipt(device_case[0] / "case", "mms_run")[0])
    errors = json.loads(products["mms_errors"].read_text())
    (target,) = errors["targets"]
    assert target["steps"] == errors["steps"] > 1 and errors["regions"]["wall_touch"] > 0
    rms = {row["field"]: row["absolute_Hp_RMS"] for row in target["rows"] if row["region"] == "all"}
    assert all(np.isfinite(value) for value in rms.values())
    # Regression bound, about ten times the errors measured at t = 6.9e-4 (37 steps): 9.5e-4, 9.9e-5, 5.0e-4.
    assert max(rms["n"], rms["Te"], rms["Ti"]) < 1e-2


def test_parallel_transpose_is_stored_transpose(parallel_operators):
    # application.py stores C and CT from separate routes; D = -H^-1 C^T relies on CT == C^T.
    _, ops = parallel_operators
    difference = abs(ops["CT"] - ops["C"].T)
    assert difference.max() <= 1e-13 * abs(ops["C"]).max()


def test_parallel_gradient_and_divergence_are_adjoint(parallel_operators):
    # G = H^-1 C and D = -H^-1 C^T (application.py), so <G a, b>_H = -<a, D b>_H.
    H, ops = parallel_operators
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, H.size))
    left, right = b @ (H * (ops["G"] @ a)), -a @ (H * (ops["D"] @ b))
    assert abs(left - right) <= 1e-12 * np.linalg.norm(H * a) * np.linalg.norm(b) * abs(ops["C"]).max() / H.min()


def test_parallel_divergence_conserves_interior_mass(parallel_operators):
    # linear_ops.gradient: G 1 = H^-1 C 1 = 0, so 1^T H D a = -(C 1)^T a = 0 and only the wall lift changes the total.
    H, ops = parallel_operators
    scale = abs(ops["C"]).max()
    assert np.abs(ops["C"] @ np.ones(H.size)).max() <= 1e-12 * scale
    a = np.random.default_rng(1).standard_normal(H.size)
    assert abs(np.sum(H * (ops["D"] @ a))) <= 1e-12 * scale * np.abs(a).sum()


def test_build_stages_are_deterministic(device_case, tmp_path):
    root, deck = device_case
    case = root / "case"
    _, config = load_deck(deck, {})
    options = resolve_case_options(config)
    inputs = {}
    for name, payload in (("metric", options.metric), ("field_table", options.metric),
                          ("perpendicular_operators", (replace(options.perpendicular, map_periods=8,
                                                                covered_periods=8), 1))):
        out = tmp_path / name
        out.mkdir()
        products, *_ = _execute(name, payload, out, inputs, _settings(name))
        inputs.update(products)
        first = receipt_products(stage_receipt(case, name)[0])
        for role, path in products.items():
            _assert_same_arrays(Path(first[role]), Path(path))


def _assert_same_arrays(first, second):
    if first.is_dir():
        names = sorted(p.relative_to(first) for p in first.rglob("*") if p.suffix in (".npy", ".npz"))
        assert names == sorted(p.relative_to(second) for p in second.rglob("*") if p.suffix in (".npy", ".npz"))
        for name in names:
            _assert_same_arrays(first / name, second / name)
        return
    if first.suffix == ".npy":
        assert np.array_equal(np.load(first), np.load(second)), first
        return
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        assert sorted(a.files) == sorted(b.files)
        for key in a.files:
            if key.endswith("_json") or key == "meta":
                assert _without_timing(json.loads(a[key].item())) == _without_timing(json.loads(b[key].item())), key
            else:
                assert np.array_equal(a[key], b[key]), (first, key)


def _without_timing(value):
    # The spline fit diagnostics record wall-clock seconds, so the metric cache bytes differ between
    # builds, and the field-table identity (arm_sha256) hashes those bytes (field_table.py).
    if isinstance(value, dict):
        return {key: _without_timing(item) for key, item in value.items() if key not in ("seconds", "arm_sha256")}
    return value
