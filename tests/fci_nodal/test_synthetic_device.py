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


def test_published_hits_follow_the_wall_trace_planes(device_case):
    from drbx.fci_nodal.case.reference import wall_geometry

    case, _ = device_case
    assert not (case / "tracing" / "wall_rows.npz").exists()
    with CaseReader(case / "case.nc") as reader:
        width = reader.metadata["nodes_per_plane"]
        nodes = width * reader.metadata["eta_planes"]
        for owner in range(reader.metadata["owners"]):
            points, launches = wall_geometry(reader, owner)
            trace = read_csr(reader, "parallel/wall_hits/trace", owner, nodes)
            assert trace.shape[0] == len(points) == len(launches)
            np.testing.assert_array_equal(trace.indices // width,
                                          np.repeat(launches // width, np.diff(trace.indptr)))


PHYSICAL = dict(center=(.5, 0.), width=.15, amplitude=(.5, 0., 0.), background=(1., 1., 1.), wall_law="floating_wall")


@pytest.fixture(scope="module")
def blob_case(device_case):
    import jax
    jax.config.update("jax_enable_x64", True)
    from drbx.fci_nodal.case._physical_run import setup
    from drbx.fci_nodal.drb.owner_operator import owner_timestep

    runtime = RuntimeOptions(resolution=16, symmetry="nfp", field_periods=8)
    inputs = dict(case=device_case[0] / "case.nc")
    resolution, force, _, update, stage, u = setup(dict(runtime=runtime, physical=PHYSICAL), inputs)
    options = dict(runtime=runtime, physical=dict(PHYSICAL, amplitude=(0., 0., 0.)))
    background = setup(options, inputs)[-1]
    return resolution, force, update, stage, u, background, float(owner_timestep(resolution)[1])


def advance(case, u, steps, plan=None):
    from drbx.fci_nodal.drb.owner_operator import owner_step

    resolution, force, update, stage, *_, dt = case
    plan = resolution.plan if plan is None else plan
    for _ in range(steps):
        u = owner_step(lambda v, m: (force(v, m, plan=plan)[0], None), u, 0., dt, prepare=lambda _: stage,
                       update=update, observe=lambda _: None, m0=stage)[0]
    return u


def weighted(case, values):
    import jax.numpy as jnp

    resolution = case[0]
    return jnp.sum(jnp.where(resolution.node_active, resolution.plan.wall_ops.H * values, 0.))


def test_deck_runs_a_seeded_blob(device_case):
    case, deck = device_case
    physical = deck.parent / "physical.toml"
    physical.write_text(deck.read_text().replace("[mms]\nstop_after_first = true\n", "")
                        + "\n[physics]\nchi = [0.01, 400.0, 11.0, 0.0, 0.0, 0.06]\n"
                        + "\n[physical]\ncenter = [0.5, 0.0]\nwidth = 0.15\nsteps = 3\n")
    assert main(["run", str(physical)]) == 0
    (result,) = (case / "physical_run").glob("*/result.json")
    summary = json.loads(result.read_text())
    assert summary["steps"] == len(summary["step_seconds"]) == 3 and len(summary["particles"]) == 4
    assert 0 < summary["dt"] < np.inf and np.isfinite(summary["particles"]).all()
    assert summary["positivity_bound"]["bounds_Vi_Ve"] == [None, None]
    assert np.isfinite(summary["positivity_bound"]["bounds_n_Te_Ti"]).all()
    assert (result.parent / "owners" / "owner0000" / "nodal_state.npy").is_file()


def test_blob_run_is_deterministic(blob_case):
    first, second = (np.asarray(advance(blob_case, blob_case[4], 2)) for _ in range(2))
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


def test_resistivity_tangent_matches_central_difference(blob_case):
    import jax
    import jax.numpy as jnp
    from dataclasses import replace

    plan, u = blob_case[0].plan, blob_case[4]

    def objective(nu):
        return weighted(blob_case, advance(blob_case, u, 2, replace(plan, nu=nu))[:, 4] ** 2)

    _, tangent = jax.jvp(objective, (plan.nu,), (jnp.ones_like(plan.nu),))
    h = 1e-3 * plan.nu
    difference = (objective(plan.nu + h) - objective(plan.nu - h)) / (2 * h)
    assert jnp.isfinite(tangent) and tangent != 0
    assert abs(tangent - difference) <= 1e-6 * abs(tangent), (float(tangent), float(difference))



@pytest.mark.parametrize("chi_te", [0., 0.4])
def test_electron_heat_tangent_is_finite_at_and_near_zero_diffusion(blob_case, chi_te):
    import jax
    from dataclasses import replace

    plan, u = blob_case[0].plan, blob_case[4]

    def objective(c):
        return weighted(blob_case, (advance(blob_case, u, 2, replace(plan, chi=plan.chi.at[1].set(c))) - u)[:, 1] ** 2)

    _, tangent = jax.jvp(objective, (chi_te,), (1.,))
    h = 1e-3 * max(chi_te, 1.)
    f = {k: objective(chi_te + k * h) for k in ((0, 1, 2) if chi_te == 0 else (-1, 1))}
    # One-sided second-order difference at chi_te = 0, where chi_te < 0 is not physical.
    difference = (4 * f[1] - 3 * f[0] - f[2]) / (2 * h) if chi_te == 0 else (f[1] - f[-1]) / (2 * h)
    assert np.isfinite(tangent) and abs(tangent - difference) <= 1e-5 * abs(tangent), (tangent, difference)


@pytest.mark.parametrize("chi_te", [0., 1e-3, 0.4])
def test_floating_wall_load_derivatives_at_and_near_zero_diffusion(blob_case, chi_te):
    import jax
    import jax.numpy as jnp
    from dataclasses import replace
    from drbx.fci_nodal.drb.walls import floating_viscous_load

    plan, closure = blob_case[0].plan, blob_case[3].wall.closure
    rng = np.random.default_rng(5)
    size = len(plan.q["sg"])
    traces = jnp.asarray(np.column_stack((rng.uniform(.5, 1.5, (size, 3)), rng.standard_normal((size, 2)))))
    active, direction = jnp.asarray(rng.random(size) < .8), jnp.asarray(rng.standard_normal(traces.shape))

    def load(t, c=chi_te):
        return jnp.sum(floating_viscous_load(replace(plan, chi=plan.chi.at[1].set(c)), closure, active, t) ** 2)

    _, along = jax.jvp(load, (traces,), (direction,))
    _, pullback = jax.vjp(load, traces)
    step = (load(traces + 1e-6 * direction) - load(traces - 1e-6 * direction)) / 2e-6
    assert np.isfinite(along) and abs(along - step) <= 1e-7 * abs(along), (along, step)
    assert abs(jnp.vdot(pullback(1.)[0], direction) - along) <= 1e-12 * abs(along)
    # The physical closure prescribes zero flux, so the load does not depend on chi_te.
    assert jax.jvp(lambda c: load(traces, c), (chi_te,), (1.,))[1] == 0


@pytest.mark.parametrize("k, name", [(0, "n"), (1, "Te"), (2, "Ti")])
def test_wall_data_rejects_flux_without_diffusion(blob_case, k, name):
    from dataclasses import replace
    from drbx.fci_nodal.drb.walls import make_wall_data

    plan, wall = blob_case[0].plan, blob_case[3].wall
    residual = wall.closure.residual
    flux = residual.q_flux.at[:, k].set(1.)
    zero = replace(plan, chi=plan.chi.at[k].set(0.))
    build = dict(wall_law=wall.closure.wall_law, z_ext=wall.closure.z_ext)
    with pytest.raises(ValueError, match=f"{name} wall flux q_flux\\[:, {k}\\] is nonzero but chi for {name} is zero"):
        make_wall_data(zero, wall, residual=residual._replace(q_flux=flux), **build)
    make_wall_data(zero, wall, residual=residual, **build)
    make_wall_data(plan, wall, residual=residual._replace(q_flux=flux), **build)


@pytest.mark.parametrize("k", [0, 1, 2])
def test_floating_wall_load_is_nan_for_traced_flux_without_diffusion(blob_case, k):
    import jax
    import jax.numpy as jnp
    from dataclasses import replace
    from drbx.fci_nodal.drb.walls import floating_viscous_load

    plan, closure = blob_case[0].plan, blob_case[3].wall.closure
    size = len(plan.q["sg"])
    traces = jnp.column_stack((jnp.ones((size, 3)), jnp.zeros((size, 2))))
    active = jnp.ones(size, bool)
    # The residual is replaced after construction, as the manufactured stage does.
    flux = closure.residual.q_flux.at[:, k].set(1.)
    given = replace(closure, residual=closure.residual._replace(q_flux=flux))

    @jax.jit
    def load(c, cl):
        return floating_viscous_load(replace(plan, chi=plan.chi.at[k].set(c)), cl, active, traces)

    assert np.isnan(load(0., given)).any()
    assert np.isfinite(load(0., closure)).all() and np.isfinite(load(.4, given)).all()


def test_restart_continues_bit_for_bit(device_case, tmp_path):
    from drbx.fci_nodal.case._physical_run import run

    inputs = dict(case=device_case[0] / "case.nc")
    runtime = RuntimeOptions(resolution=16, symmetry="nfp", field_periods=8)

    def advance_run(name, **settings):
        out = tmp_path / name
        out.mkdir()
        run(dict(runtime=runtime, physical=dict(PHYSICAL, **settings)), out, inputs)
        return out

    whole = advance_run("whole", steps=4)
    half = advance_run("half", steps=2, history_every=2)
    resumed = advance_run("resumed", steps=4, restart=half / "history" / "step-00000002")
    for name in ("node_ids.npy", "nodal_state.npy"):
        np.testing.assert_array_equal(np.load(whole / "owners/owner0000" / name),
                                      np.load(resumed / "owners/owner0000" / name))
