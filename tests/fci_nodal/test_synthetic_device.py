"""Build a nodal case on an analytic device and advance the manufactured solution."""

import json

import numpy as np
import pytest

from drbx.cli import main
from drbx.fci_nodal.case.storage import CaseReader
from drbx.fci_nodal.operators.parallel.case_sparse import path, read_csr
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
        ops["D"] = ops["CT"].multiply((-1 / H)[:, None]).tocsr()
        ops["Rwall"] = read_csr(reader, "parallel/wall_hits/trace", 0, H.size)
        wall = dict(H=H, RT=ops["Rwall"].T.tocsr(),
                    mu=reader.read(path(0, "parallel/wall_hits/flux")),
                    sg=np.sign(reader.read(path(0, "parallel/wall_hits/leg"))))
    return wall, ops


# Hp RMS errors at the first target, t = 6.9e-4 (37 SSPRK3 steps), measured on CI. They agree to 1e-11
# between jax 0.6.2 and 0.12.1, so each bound is 1.1x its value; on the axisymmetric field, halving,
# dropping or negating the wall lift raised the n error by 15-100%.
MEASURED = {"all": dict(n=1.515e-3, Te=1.816e-2, Ti=1.421e-3, Vi=4.581e-2, w=6.525e-1),
            "wall_touch": dict(Te=1.235e-2, Ti=1.217e-3, Vi=5.727e-2, w=7.008e-1, Omega=3.054e-4)}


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
    # The assembled C and CT use separate routes. With D = -H^-1 CT, the
    # adjoint relation <G a, b>_H = -<a, D b>_H requires CT = C^T.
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


def test_published_case_is_deterministic(device_case):
    case, deck = device_case
    with CaseReader(case / "case.nc") as reader:
        before = reader.case_id
    assert main(["build", str(deck)]) == 0
    assert main(["build", str(deck), "--verify-only"]) == 0
    with CaseReader(case / "case.nc") as reader:
        assert reader.case_id == before
