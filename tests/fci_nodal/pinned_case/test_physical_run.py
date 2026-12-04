"""Seeded blob on a built resolution 16 case: determinism, a coefficient tangent, particle balance and drift.

Set DRBX_FCI_NODAL_REFERENCE_CASE to a case with published owner_inputs and wall_data stages.
"""

from dataclasses import replace
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.pinned_case

PHYSICAL = dict(center=(.5, 0.), width=.1, amplitude=(.5, 0., 0.), background=(1., 1., 1.), wall_law="floating_wall")


@pytest.fixture(scope="module")
def blob_case():
    value = os.environ.get("DRBX_FCI_NODAL_REFERENCE_CASE")
    if not value:
        pytest.skip("Set DRBX_FCI_NODAL_REFERENCE_CASE to a case with owner_inputs and wall_data")
    import jax
    jax.config.update("jax_enable_x64", True)
    from drbx.fci_nodal.case._physical_run import setup
    from drbx.fci_nodal.case._receipts import receipt_products, stage_receipt
    from drbx.fci_nodal.drb.owner_operator import owner_timestep
    from drbx.fci_nodal.options import RuntimeOptions

    case = Path(value)
    inputs = {role: path for name in ("owner_inputs", "wall_data")
              for role, path in receipt_products(stage_receipt(case, name)[0]).items()}
    resolution, force, raw, project, stage, u = setup(dict(runtime=RuntimeOptions(), physical=PHYSICAL), inputs)
    background = setup(dict(runtime=RuntimeOptions(), physical=dict(PHYSICAL, amplitude=(0., 0., 0.))), inputs)[-1]
    return resolution, force, project, stage, u, background, float(owner_timestep(resolution)[1])


def advance(case, u, steps, plan=None):
    from drbx.fci_nodal.drb.owner_operator import owner_step

    resolution, force, project, stage, *_, dt = case
    plan = resolution.plan if plan is None else plan
    for _ in range(steps):
        u = owner_step(lambda v, m: (force(v, m, plan=plan)[0], None), u, 0., dt, prepare=lambda _: stage,
                       project=lambda v, m: project(v, m, plan=plan), observe=lambda _: None, m0=stage)[0]
    return u


def weighted(case, values):
    import jax.numpy as jnp

    resolution = case[0]
    return jnp.sum(jnp.where(resolution.node_active, resolution.plan.wall_ops.H*values, 0.))


def test_blob_run_is_deterministic(blob_case):
    import numpy as np

    first, second = (np.asarray(advance(blob_case, blob_case[4], 2)) for _ in range(2))
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


def test_resistivity_tangent_matches_central_difference(blob_case):
    import jax
    import jax.numpy as jnp

    plan, u = blob_case[0].plan, blob_case[4]

    def objective(nu):
        return weighted(blob_case, advance(blob_case, u, 2, replace(plan, nu=nu))[:, 4]**2)

    value, tangent = jax.jvp(objective, (plan.nu,), (jnp.ones_like(plan.nu),))
    h = 1e-3*plan.nu
    difference = (objective(plan.nu + h) - objective(plan.nu - h))/(2*h)
    assert jnp.isfinite(tangent) and tangent != 0
    assert abs(tangent - difference) <= 1e-4*abs(tangent), (float(tangent), float(difference))


def test_interior_blob_moves_no_particles_through_the_operator(blob_case):
    import jax.numpy as jnp

    _, force, _, stage, u, background, _ = blob_case
    change = (force(u, stage)[0] - force(background, stage)[0])[:, 0]
    # The seed is 1e-11 of its peak at the wall, so the walls see the same state in both evaluations.
    assert abs(weighted(blob_case, change)) <= 1e-12*weighted(blob_case, jnp.abs(change))


def test_blob_drifts_towards_weaker_field(blob_case):
    import jax.numpy as jnp

    resolution, *_, u, background, _ = blob_case
    B = jnp.sqrt(resolution.plan.q["B2"])

    def field_seen(state, base):
        excess = state[:, 0] - base[:, 0]
        return weighted(blob_case, excess*B)/weighted(blob_case, excess)

    steps = 20
    assert field_seen(advance(blob_case, u, steps), advance(blob_case, background, steps)) < field_seen(u, background)


def test_restart_continues_bit_for_bit(blob_case, tmp_path):
    import numpy as np

    from drbx.fci_nodal.case._physical_run import run
    from drbx.fci_nodal.case._receipts import receipt_products, stage_receipt
    from drbx.fci_nodal.options import RuntimeOptions

    case = Path(os.environ["DRBX_FCI_NODAL_REFERENCE_CASE"])
    inputs = {role: path for name in ("owner_inputs", "wall_data")
              for role, path in receipt_products(stage_receipt(case, name)[0]).items()}

    def advance_run(name, **settings):
        out = tmp_path/name
        out.mkdir()
        run(dict(runtime=RuntimeOptions(), physical=dict(PHYSICAL, **settings)), out, inputs)
        return out

    whole = advance_run("whole", steps=4)
    half = advance_run("half", steps=2, history_every=2)
    resumed = advance_run("resumed", steps=4, restart=half/"history"/"step-00000002")
    for name in ("node_ids.npy", "nodal_state.npy"):
        np.testing.assert_array_equal(np.load(whole/"owners/owner0000"/name), np.load(resumed/"owners/owner0000"/name))
