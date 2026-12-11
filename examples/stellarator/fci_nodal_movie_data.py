"""Prepare the HSX movie data in the environment used for the original run.

Use a checkout at revision 2d5530ca for its physical driver and case receipts.
Copy this script and its deck to the same repository-relative paths in that
checkout and install its dependencies. The deck describes the external HSX
MAKEGRID input and how to use the original 12-group archive. From the checkout
root, run

    drbx build examples/inputs/fci_nodal_movie_case.toml
    drbx run examples/inputs/fci_nodal_movie_case.toml
    PYTHONPATH=src python examples/stellarator/fci_nodal_movie_data.py

The one-step deck run prepares the wall data. This script then advances the
seeded and background states on one GPU with a compatible JAX installation
and saves their differences. Copy
the resulting archive to the same output path in the renderer's checkout.
"""

from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from drbx.deck import load_deck
from drbx.fci_nodal.case._mms_stages import _solver_scalars
from drbx.fci_nodal.case._owner_inputs import validate_inputs
from drbx.fci_nodal.case._physical_run import setup
from drbx.fci_nodal.case._receipts import receipt_products, stage_receipt
from drbx.fci_nodal.drb.owner_operator import owner_step, owner_timestep
from drbx.fci_nodal.evaluators.metric_evaluator import MetricEvaluator
from drbx.fci_nodal.operator_build.perp.sbp_setup import _layout
from drbx.fci_nodal.options import RuntimeOptions
from drbx.geometry.field_provider import FilamentCoilField
from drbx.geometry.provider_bfield import CoilFieldTable

# PARAMETERS
DECK = Path("examples/inputs/fci_nodal_movie_case.toml")
COILS = Path("examples/inputs/hsx/coils.hsx")
OUTPUT = Path("output/fci_nodal_movies/movie_data.npz")
DEVICE, STEPS, CADENCE = "gpu", 2400, 16
LINE_STEP, LINE_STEPS = 0.01, 4000

jax.config.update("jax_enable_x64", True)


def trace_blob(amplitude, label):
    options = dict(runtime=runtime, physical={**physical, "amplitude": amplitude}, device=DEVICE)
    res, force, raw, project, stage, u = setup(options, inputs)
    _, dt = owner_timestep(res)
    dt = float(dt)

    def rhs(state, data):
        value, aux = jax.block_until_ready(force(state, data))
        return value, _solver_scalars(aux)

    times, density, potential = [], [], []
    check = jax.jit(lambda v: jnp.all(jnp.isfinite(v)) & jnp.all(v[:, :3] > 0))
    t = 0.
    for k in range(STEPS + 1):
        if k % CADENCE == 0 or k == STEPS:
            if not bool(check(u)):
                raise ArithmeticError(f"{label}: nonfinite or nonpositive state at step {k}")
            times.append(t)
            density.append(np.asarray(u[:, 0], dtype=np.float32))
            psi = raw(u, stage.wall)[1]["psi"]
            potential.append(np.asarray(psi - u[:, 0] * u[:, 2], dtype=np.float32))
            print(f"{label}: step {k}/{STEPS}, t = {t:.5g}", flush=True)
        if k < STEPS:
            u = owner_step(rhs, u, t, dt, prepare=lambda _: stage, project=project,
                           observe=lambda _: None, m0=stage)[0]
            jax.block_until_ready(u)
            t += dt
    return np.asarray(times), np.asarray(density), np.asarray(potential), res


def field_lines(metric, vessel, n_eta):
    tokens = vessel.read_text().split()
    n_phi, n_theta, nfp = map(int, tokens[1:4])
    rz = np.asarray(tokens[4:], float).reshape(n_phi, 2 * n_theta + 1)[:, 1:].reshape(n_phi, n_theta, 2)
    field = FilamentCoilField.from_makegrid(COILS, {i + 1: 10722.0 for i in range(6)})
    bounds = [(coord.min() - .05, coord.max() + .05) for coord in np.moveaxis(rz, -1, 0)]
    table = CoilFieldTable.from_provider(field, R_bounds=bounds[0], Z_bounds=bounds[1], shape=(40, 40, 40))
    period, centre = 2 * np.pi / nfp, rz.mean(1)
    angles = -np.pi + (np.arange(360) + .5) * (2 * np.pi / 360)
    dr, dz = np.moveaxis(rz - centre[:, None], -1, 0)
    wall_r = jnp.asarray([np.interp(angles, np.arctan2(z, r), np.hypot(r, z), period=2 * np.pi)
                          for r, z in zip(dr, dz)])
    centre = jnp.asarray(centre)

    def inside(xyz):
        phi = jnp.mod(jnp.arctan2(xyz[:, 1], xyz[:, 0]), period)
        p = jnp.clip(jnp.round(phi / period * (n_phi - 1)).astype(int), 0, n_phi - 1)
        r = jnp.hypot(xyz[:, 0], xyz[:, 1]) - centre[p, 0]
        z = xyz[:, 2] - centre[p, 1]
        a = jnp.clip(((jnp.arctan2(z, r) + np.pi) / (2 * np.pi) * 360).astype(int), 0, 359)
        return jnp.hypot(r, z) < wall_r[p, a]

    def direction(xyz):
        b = table.B(xyz)
        return b / jnp.linalg.norm(b, axis=-1, keepdims=True)

    def advance(carry, _):
        p, alive = carry
        h = LINE_STEP
        k1 = direction(p)
        k2 = direction(p + .5 * h * k1)
        k3 = direction(p + .5 * h * k2)
        k4 = direction(p + h * k3)
        q = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        alive = alive & inside(q)
        return (jnp.where(alive[:, None], q, p), alive), (p, alive)

    theta = np.linspace(0, 2 * np.pi, 10, endpoint=False) + .3
    seeds = jnp.asarray(metric.position(np.stack([np.full_like(theta, .93), theta,
                                                   np.full_like(theta, np.pi / n_eta)], -1)))
    _, (paths, alive) = jax.lax.scan(advance, (seeds, inside(seeds)), None, length=LINE_STEPS)
    stops = np.asarray(alive).sum(0) + 1
    lines = [np.asarray(paths[:i, j], dtype=np.float32) for j, i in enumerate(stops) if 20 < i < LINE_STEPS]
    packed = np.empty(len(lines), dtype=object)
    packed[:] = lines
    return packed


_, config = load_deck(DECK)
case = config["fci_nodal"].case_dir
physical, runtime = asdict(config["physical"]), RuntimeOptions(**asdict(config["physics"]))
inputs = {role: path for name in ("owner_inputs", "wall_data")
          for role, path in receipt_products(stage_receipt(case, name)[0]).items()}
owner = validate_inputs(inputs, parts=1)[0]
layout = _layout(dict(owner.manifest, n=owner.manifest["N"]))
products = receipt_products(stage_receipt(case, "metric")[0])
with np.load(products["metric_cache"], allow_pickle=False) as cache:
    metric = MetricEvaluator.from_cache_payload(cache, prefix="metric_evaluator_")

times, n, phi, res = trace_blob(physical["amplitude"], "Seeded run")
background_times, background_n, background_phi, _ = trace_blob((0., 0., 0.), "Background run")
if not np.array_equal(times, background_times):
    raise ValueError("The seeded and background snapshot times differ")
ids = np.asarray(res.q.nodes.ids_by_owner[0], dtype=np.int32)
P, E = layout.P, layout.n_eta
plane, local = np.divmod(ids, P)
eta = (plane + .5) * 2 * np.pi / E
xyz = metric.position(np.stack([layout.node_u[local], layout.node_theta[local], eta], -1))
theta, eta = np.meshgrid(np.linspace(0, 2 * np.pi, 129), np.linspace(0, 2 * np.pi, 385), indexing="ij")
shell_coord = np.stack([np.ones_like(theta), theta, eta], -1)
shell = metric.position(shell_coord.reshape(-1, 3)).reshape(shell_coord.shape)
lines = field_lines(metric, config["geometry"].vessel_path, E)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUTPUT, t=times, dn=n - background_n, dphi=phi - background_phi,
                    xyz=np.asarray(xyz, np.float32), plane=plane, local=local, active=np.asarray(res.node_active),
                    node_u=layout.node_u, node_theta=layout.node_theta, P=P, n_eta=E,
                    shell=np.asarray(shell, np.float32), lines=lines)
print(f"Wrote {OUTPUT} with {len(times)} snapshots and {len(lines)} field lines.", flush=True)
