"""Opt-in toroidal sharding of the four-field turbulence step."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from drbx.native import stellarator_turbulence as st

ROOT = Path(__file__).resolve().parents[1]

# Runs in a fresh interpreter: the host device count is fixed before JAX starts.
CASE = r"""
import json, re, sys
import jax
import numpy as np
from drbx.geometry import build_rotating_ellipse_geometry
from drbx.native import fci_operators, stellarator_turbulence as st
from drbx.native.electromagnetic import EmPhysics

assert jax.local_device_count() == 2
geometry = build_rotating_ellipse_geometry((6, 8, 4), limiter_radius=0.6)
physics = EmPhysics(electromagnetic=sys.argv[1] == "electromagnetic")
if sys.argv[1] == "drop":
    fci_operators._plane_block_fits = lambda *a, **k: (False, "forced off in the test")
states, advance = [], st.advance_checked

placements, collectives, checked_steps = [], [], {}


def where(state):
    # For each field: the devices it lives on and which toroidal planes each holds.
    return {name: sorted((d.id, *i[2].indices(value.shape[2])[:2])
                  for d, i in value.sharding.devices_indices_map(value.shape).items())
            for name, value in state.field_items()}


def keep_states(*args, **kwargs):
    placements.append(("in", where(args[1])))
    if args[1].density.sharding.num_devices == 2 and not collectives:
        checked, carry = args[0], (jax.numpy.zeros((), "int32"), args[1], args[2], jax.numpy.asarray(True))
        text = checked.func.lower(*checked.args, carry, *args[4:]).compile().as_text()
        for line in text.splitlines():
            op = re.search(r" (all-gather|all-to-all|all-reduce|collective-permute)(?:-start)?\(", line)
            if op:
                collectives.append(op[1])
    checked_steps[args[1].density.sharding.num_devices] = args[0], args[1:3], args[4]
    out = advance(*args, **kwargs)
    placements.append(("out", where(out[0])))
    states.append({name: np.asarray(value, dtype=np.float64) for name, value in out[0].field_items()})
    return out

st.advance_checked = keep_states
said, runs = [], {}
for mode in (False, True):
    runs[mode] = st.run_stellarator_turbulence(geometry, steps=3, dt=2.0e-3, seed=1, sheath_sink=True,
                                               physics=physics, shard_toroidal=mode, say=said.append,
                                               distributed_blocks=mode and sys.argv[1] == "distributed")
half = len(states) // 2

derivatives = []
if sys.argv[1] == "plane_blocks":
    rng = np.random.default_rng(2)
    direction = [rng.standard_normal(geometry.shape) for _ in range(5)]

    def derivative(count):
        # Jacobian products of one checked step, forward along ``direction`` and in reverse from it.
        checked, (state, phi), dt = checked_steps[count]
        leaves, tree = jax.tree.flatten((state, phi))
        seed = [jax.device_put(d, leaf.sharding) for d, leaf in zip(direction, leaves)]

        def step(leaves):
            _done, new, new_phi, _ok = checked((jax.numpy.zeros((), "int32"), *jax.tree.unflatten(tree, leaves),
                                                jax.numpy.asarray(True)), dt)
            return jax.tree.leaves((new, new_phi))

        forward = jax.jvp(step, (leaves,), (seed,))[1]
        reverse = jax.vjp(step, leaves)[1](seed)[0]
        return [np.asarray(a) for a in forward], [np.asarray(a) for a in reverse]

    one, two = derivative(1), derivative(2)
    derivatives = [float(max(np.max(np.abs(a - b)) for a, b in zip(x, y)) / max(np.max(np.abs(a)) for a in x))
                   for x, y in zip(one, two)]
fields = [f for f in ("density_frames", "omega_frames", "times", "particle_content", "target_flux",
                      "apar_frames", "energies") if getattr(runs[False], f) is not None]
print(json.dumps({
    "state": max(float(np.max(np.abs(a[n] - b[n])) / max(np.max(np.abs(a[n])), 1e-300))
                 for a, b in zip(states[:half], states[half:]) for n in a),
    "outputs": max(float(np.max(np.abs(getattr(runs[False], f) - getattr(runs[True], f)))
                         / max(np.max(np.abs(getattr(runs[False], f))), 1e-300)) for f in fields),
    "split": sum("split over 2 devices" in line for line in said),
    "placements": placements[len(placements) // 2:],  # the split run's inputs and step outputs
    "steps": half,
    "collectives": {kind: collectives.count(kind) for kind in set(collectives)},
    "derivatives": derivatives,
}))
"""


def _two_cpu_env() -> dict[str, str]:
    # A parent JAX_NUM_CPU_DEVICES takes precedence over the XLA device count.
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2")
    env.pop("DRBX_HOST_DEVICE_COUNT", None)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    return env


def _two_device_run(preconditioner: str) -> dict:
    env = _two_cpu_env()
    done = subprocess.run([sys.executable, "-c", CASE, preconditioner], capture_output=True, text=True,
                          env=env, timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-4000:]
    return {**json.loads(done.stdout.strip().splitlines()[-1]),
            "dropped": "plane-block preconditioner skipped" in done.stderr}


@pytest.mark.parametrize("preconditioner", ["plane_blocks", "drop", "electromagnetic", "distributed"])
def test_split_step_matches_the_single_device_step(preconditioner):
    # Partitioned sums reorder the additions, so the split run agrees to a few ulp, not bit for bit.
    if preconditioner == "distributed":
        import solvax

        if not hasattr(solvax, "block_jacobi_from_operator"):
            pytest.skip("requires SOLVAX slab block Jacobi")
    result = _two_device_run(preconditioner)
    assert result["split"] == 1 and result["steps"] == 3
    assert result["dropped"] == (preconditioner == "drop")
    # The real state going into each step and coming out of it lives on both devices, two planes each.
    assert len(result["placements"]) == 6
    for _which, fields in result["placements"]:
        for slabs in fields.values():
            assert slabs == [[0, 0, 2], [1, 2, 4]], fields
    assert result["state"] <= 1e-14 and result["outputs"] <= 1e-14, result
    # Every stage exchanges its fields once each way and every operator application its one field;
    # the rest are Krylov reductions. The four stages are unrolled on CPU and share each solve's wall source.
    # Newer JAX merges the two directions on two devices, which halves the count.
    # These are places in the compiled program. A loop body counts once, however often it runs.
    collectives, solves = result["collectives"], 3 if preconditioner == "electromagnetic" else 1
    assert set(collectives) == {"all-reduce", "collective-permute"}, collectives
    assert collectives["collective-permute"] <= 4 * (2 + 10 * solves) + 2 * solves, collectives
    # Forward and reverse mode, compared for the plane blocks only.
    assert len(result["derivatives"]) == (2 if preconditioner == "plane_blocks" else 0), result["derivatives"]
    assert all(d <= 1e-12 for d in result["derivatives"]), result["derivatives"]


@pytest.mark.parametrize("option", [{"project_mean_zero": True}, {"target_mean_phi": 0.0}, {"pin_point": (0, 0, 0)}])
def test_slab_solver_refuses_a_mean_or_a_pinned_cell(option):
    from drbx.geometry import ConservativeStencilBuilder, build_rotating_ellipse_geometry
    from drbx.geometry.fci_geometry import build_conservative_stencil_from_field
    from drbx.native.fci_operators import PerpLaplacianInverseSolver

    geometry = build_rotating_ellipse_geometry((6, 8, 4))
    builder = ConservativeStencilBuilder(build_conservative_stencil_from_field.build_fn)
    solver = PerpLaplacianInverseSolver(geometry, builder, **option)
    with pytest.raises(ValueError, match=next(iter(option))):
        solver.on_slab(None, geometry, solver.face_projectors, None)
    assert PerpLaplacianInverseSolver(geometry, builder).on_slab(None, geometry, solver.face_projectors, None)


class _Device:
    platform = "cpu"


def test_cpu_mesh_charges_local_tasks_once(monkeypatch):
    from types import SimpleNamespace

    import solvax
    from jax.experimental import multihost_utils

    from drbx.native import fci_operators as ops

    mesh = SimpleNamespace(size=8, local_devices=[_Device(), _Device()], is_multi_process=True)
    monkeypatch.setattr(ops, "_local_tasks", lambda: 4)
    monkeypatch.setattr(multihost_utils, "process_allgather", lambda x: x)
    monkeypatch.setattr(solvax, "block_jacobi_bytes", lambda *a, **kw: {"peak": 100}, raising=False)

    def probe(*args, **kwargs):
        raise RuntimeError("reached block construction")

    monkeypatch.setattr(solvax, "block_jacobi_from_operator", probe, raising=False)

    def build():
        return ops.build_plane_block_preconditioner(lambda x: x, (4, 4, 8), mesh=mesh)

    # Two local devices require 200 bytes, exactly half this rank's budget.
    monkeypatch.setattr(ops, "available_memory", lambda device=None, *, local_tasks=1: 400)
    with pytest.raises(RuntimeError, match="reached block construction"):
        build()
    monkeypatch.setattr(ops, "available_memory", lambda device=None, *, local_tasks=1: 399)
    with pytest.warns(RuntimeWarning, match="estimated plane-block peak"):
        assert build() is None
    # The unknown-memory fallback caps all eight devices together at 2 GB.
    monkeypatch.setattr(ops, "available_memory", lambda device=None: None)
    monkeypatch.setattr(solvax, "block_jacobi_bytes", lambda *a, **kw: {"peak": 300_000_000})
    with pytest.warns(RuntimeWarning, match="estimated plane-block peak"):
        assert build() is None


@pytest.mark.parametrize("count, mode, shape, expected", [
    (1, True, (64, 64, 64), None),        # one device: nothing to split
    (2, False, (64, 64, 64), None),       # off by default
    (2, True, (6, 8, 4), 2),              # on: any size
])
def test_device_choice(monkeypatch, count, mode, shape, expected):
    monkeypatch.setattr(st.jax, "local_devices", lambda: [_Device()] * count)
    devices = st.toroidal_devices(shape, mode)
    assert (None if devices is None else len(devices)) == expected


def test_planes_that_do_not_divide_are_refused(monkeypatch):
    monkeypatch.setattr(st.jax, "local_devices", lambda: [_Device()] * 2)
    with pytest.raises(ValueError, match="3 toroidal planes do not divide among 2 devices"):
        st.toroidal_devices((6, 8, 3), True)
    with pytest.raises(ValueError, match="shard_toroidal must be"):
        st.toroidal_devices((6, 8, 4), "auto")


@pytest.mark.parametrize("value, expected", [("true", True), ("false", False)])
def test_deck_accepts_each_switch_value(tmp_path, value, expected):
    from drbx.deck import load_deck

    deck = tmp_path / "turbulence.toml"
    deck.write_text('[model]\nbackend = "stellarator_turbulence"\n[rotating_ellipse]\nshape = [6, 8, 4]\n'
                    f"[run]\nsteps = 1\ndt = 1e-3\nshard_toroidal = {value}\n")
    assert load_deck(deck)[1]["run"].shard_toroidal == expected


def test_global_sharding_requires_a_python_caller():
    from drbx.deck import load_deck

    with pytest.raises(ValueError, match="shard_toroidal"):
        load_deck({"model": {"backend": "stellarator_turbulence"}, "rotating_ellipse": {"shape": [6, 8, 4]},
                   "run": {"steps": 1, "dt": 1e-3, "shard_toroidal": "global"}})


# The solver built for a split run holds only the split plane blocks: no full copy on the first device.
SOLVER = r"""
import json
import jax
from drbx.geometry import build_rotating_ellipse_geometry
from drbx.native import stellarator_turbulence as st
from drbx.native.fci_4_field_rhs import Fci4FieldBlobParameters

geometry = build_rotating_ellipse_geometry((6, 8, 4), limiter_radius=0.6)
place = st.toroidal_placement(geometry.shape, st.toroidal_devices(geometry.shape, True))
solver = st.build_four_field_phi_solver(
    geometry, Fci4FieldBlobParameters(rho_star=1.0, phi_inversion_tol=5e-5),
    conservative_stencil_builder=st.ConservativeStencilBuilder(st.build_conservative_stencil_from_field.build_fn),
    face_projectors=st.build_perp_laplacian_face_projectors(geometry), use_plane_blocks=True, place=place)
blocks = solver.plane_preconditioner.blocks
print(json.dumps(sorted((d.id, *i[0].indices(blocks.shape[0])[:2])
                        for d, i in blocks.sharding.devices_indices_map(blocks.shape).items())))
"""


def test_split_solver_holds_only_split_plane_blocks():
    env = _two_cpu_env()
    done = subprocess.run([sys.executable, "-c", SOLVER], capture_output=True, text=True, env=env, timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-4000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [[0, 0, 2], [1, 2, 4]]


def test_deck_union_keys_take_the_first_type_the_value_fits(tmp_path):
    from drbx.deck import _coerce

    assert _coerce(bool | str, True, "key", tmp_path) is True
    assert _coerce(bool | str, "auto", "key", tmp_path) == "auto"
    with pytest.raises(ValueError):
        _coerce(bool | int, "text", "key", tmp_path)


def test_global_placement_is_explicit_and_electrostatic(monkeypatch):
    devices = (_Device(), _Device())
    monkeypatch.setattr(st.jax, "local_devices", lambda: devices[:1])
    monkeypatch.setattr(st.jax, "devices", lambda: devices)
    assert st.toroidal_devices((6, 8, 4), True) is None
    assert st.toroidal_devices((6, 8, 4), "global") == devices
    with pytest.raises(ValueError, match="do not divide"):
        st.toroidal_devices((6, 8, 3), "global")
    with pytest.raises(ValueError, match="electrostatic"):
        st.run_stellarator_turbulence(None, steps=1, dt=1.e-3, shard_toroidal="global",
                                     physics=st.EmPhysics(electromagnetic=True))


@pytest.mark.parametrize("version", [(0, 12, 1), (0, 12, 2), (0, 13, 0), (1, 0, 0)])
def test_cached_cpu_collective_preflight(monkeypatch, version):
    from types import SimpleNamespace

    devices = (_Device(), _Device())
    config = SimpleNamespace(jax_enable_compilation_cache=True, jax_compilation_cache_dir="cache")
    runtime = SimpleNamespace(devices=lambda: devices, local_devices=lambda: devices,
                              process_count=lambda: 2, config=config, __version_info__=version,
                              __version__=".".join(map(str, version)))
    monkeypatch.setattr(st, "jax", runtime)
    shape = (6, 8, 4)
    with pytest.raises(RuntimeError, match="DRBX_DISABLE_COMPILATION_CACHE"):
        st.toroidal_devices(shape, "global")
    assert config.jax_enable_compilation_cache
    assert st.toroidal_devices(shape, True) == devices
    config.jax_enable_compilation_cache = False
    assert st.toroidal_devices(shape, "global") == devices
    config.jax_enable_compilation_cache = True
    config.jax_compilation_cache_dir = None
    assert st.toroidal_devices(shape, "global") == devices
    config.jax_compilation_cache_dir = "cache"
    runtime.__version_info__, runtime.__version__ = (0, 11, 2), "0.11.2"
    assert st.toroidal_devices(shape, "global") == devices
    runtime.__version_info__, runtime.__version__ = version, ".".join(map(str, version))
    monkeypatch.setattr(_Device, "platform", "gpu")
    assert st.toroidal_devices(shape, "global") == devices
    monkeypatch.setattr(_Device, "platform", "cpu")
    runtime.process_count = lambda: 1
    assert st.toroidal_devices(shape, "global") == devices


def test_global_plane_budget_agrees_before_probing(monkeypatch):
    import numpy as np
    from jax.experimental import multihost_utils

    from drbx.native import fci_operators as ops

    monkeypatch.setattr(ops.jax, "process_count", lambda: 2)
    monkeypatch.setattr(multihost_utils, "process_allgather", lambda fits: np.array([fits, False]))
    with pytest.warns(RuntimeWarning, match="at least one rank"):
        assert ops.build_plane_block_preconditioner(
            lambda x: pytest.fail("probe after peer declined"), (4, 4, 4),
            global_blocks=True, max_factor_bytes=1e6,
        ) is None


def test_float32_plane_extraction():
    import solvax

    if not hasattr(solvax, "block_jacobi_from_operator"):
        pytest.skip("requires the SOLVAX block builder")
    case = r"""
import jax
import jax.numpy as jnp
import numpy as np

from drbx.native import fci_operators as ops

assert jax.local_device_count() == 2
mesh = jax.sharding.Mesh(np.asarray(jax.devices()), ("z",))
shape = (4, 4, 8)
diagonal = 3.1 + jnp.arange(shape[2], dtype=jnp.float32) / 8


def apply(x):
    x = x.astype(jnp.float32)
    return diagonal * x - jnp.roll(x, 1, axis=0) - 0.3 * jnp.roll(x, 1, axis=2)


pre = ops.build_plane_block_preconditioner(apply, shape, mesh=mesh, max_factor_bytes=1e6)
assert pre is not None
assert pre.blocks.dtype == jnp.float32
assert sorted((s.index[0].start, s.index[0].stop) for s in pre.blocks.addressable_shards) == [(0, 4), (4, 8)]
# The diagonal blocks exclude the periodic coupling between adjacent z planes.
rhs = jnp.sin(jnp.arange(128, dtype=jnp.float32)).reshape(shape)
x = pre(rhs.ravel()).reshape(shape)
np.testing.assert_allclose(diagonal * x - jnp.roll(x, 1, axis=0), rhs, rtol=2e-6, atol=5e-7)
"""
    subprocess.run([sys.executable, "-c", case], env=_two_cpu_env(), timeout=120, check=True)


@pytest.mark.parametrize("decline", [2, 3])
def test_global_plane_validation_before_placement(monkeypatch, decline):
    import numpy as np
    from jax.experimental import multihost_utils

    from drbx.native import fci_operators as ops

    votes = []

    def gather(valid):
        votes.append(bool(valid))
        return np.array([valid, len(votes) != decline])

    monkeypatch.setattr(ops.jax, "process_count", lambda: 2)
    monkeypatch.setattr(multihost_utils, "process_allgather", gather)
    with pytest.warns(RuntimeWarning):
        assert ops.build_plane_block_preconditioner(
            lambda x: x, (2, 2, 4), global_blocks=True, max_factor_bytes=1e6,
            place=lambda _: pytest.fail("placement after peer rejected a block"),
        ) is None
    assert votes == [True] * decline


def test_plane_major_krylov_layout_and_adjoint(monkeypatch):
    from types import SimpleNamespace

    import jax
    import jax.numpy as jnp
    import numpy as np

    from drbx.native import fci_operators as ops

    rhs = jnp.arange(1., 25., dtype=jnp.float64).reshape(2, 3, 4)
    weights = 1. + rhs / 24
    solver = SimpleNamespace(plane_major=True, plane_preconditioner=lambda x: x / weights.ravel(),
                             maxiter=3, restart=12, tol=1e-11, require_converged=True)

    def solve(b):
        def apply(x):
            return weights * x + 0.05 * jnp.roll(x, 1, axis=2)

        return ops.PerpLaplacianInverseSolver._gmres_flat(solver, apply, b, 0.1 * rhs)[0]

    original = ops.solvax_linear_solve

    def check_layout(op, b, *args, **kwargs):
        np.testing.assert_array_equal(b, jnp.moveaxis(rhs, 2, 0).ravel())
        return original(op, b, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ops, "solvax_linear_solve", check_layout)
        x = solve(rhs)
    assert np.linalg.norm(weights * x + 0.05 * jnp.roll(x, 1, axis=2) - rhs) <= solver.tol * np.linalg.norm(rhs)
    y = jax.grad(lambda b: jnp.sum(solve(b) * rhs))(rhs)
    assert np.linalg.norm(weights * y + 0.05 * jnp.roll(y, -1, axis=2) - rhs) <= solver.tol * np.linalg.norm(rhs)


def test_lu_plane_storage_and_placement(monkeypatch):
    import jax
    import jax.numpy as jnp
    import numpy as np

    from drbx.native import fci_operators as ops

    shape = (2, 3, 4)
    place = st.toroidal_placement(shape, tuple(jax.devices()[:2]))
    build = ops.build_plane_block_preconditioner
    matrix_bytes = 8 * 4 * 6**2
    with pytest.warns(RuntimeWarning, match="max_factor_bytes"):
        assert build(lambda x: x, shape, inverse=False, max_factor_bytes=matrix_bytes) is None

    monkeypatch.setattr(ops, "_INVERSE_CHUNK_BYTES", matrix_bytes // 4)
    factor = jax.scipy.linalg.lu_factor

    def checked(a):
        assert a.shape[0] == 1
        return factor(a)

    monkeypatch.setattr(jax.scipy.linalg, "lu_factor", checked)
    pre = build(lambda x: jnp.flip(x, 0) * 2, shape, inverse=False, place=place,
                max_factor_bytes=matrix_bytes + 4 * 4 * 6)
    assert all(a.sharding.spec[0] == "z" for a in pre.blocks)
    x = jnp.arange(24.0).reshape(shape)
    compiled = st._jit_with_array_arguments(pre, x.ravel(), place=place)
    if jax.device_count() >= 2:
        assert len(compiled.args[0]) == 2
    np.testing.assert_allclose(compiled(x.ravel()), (jnp.flip(x, 0) / 2).ravel())


def test_plane_major_lu_primal_and_adjoint_on_two_cpu_devices():
    """Force real slab ownership even when the parent test process has one device."""
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_NUM_CPU_DEVICES="2",
               JAX_ENABLE_X64="true", JAX_ENABLE_COMPILATION_CACHE="false")
    env.pop("DRBX_HOST_DEVICE_COUNT", None)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), env.get("PYTHONPATH", "")])
    case = r"""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from drbx.native import fci_operators as ops, stellarator_turbulence as st

assert jax.local_device_count() == 2
shape = (2, 3, 4)
place = st.toroidal_placement(shape, tuple(jax.devices()))
index = np.arange(24.0).reshape(shape)
rhs = place(np.sin(index + 0.2))
assert not rhs.is_fully_replicated and rhs.sharding.spec[2] == "z"
seed = place(np.cos(index * 0.7))
weights = 2 + index / 24


def plane(x):
    return weights * jnp.flip(x, 0) + 0.1 * jnp.roll(x, 1, axis=1)


def apply(x):
    return plane(x) + 0.05 * jnp.roll(x, 1, axis=2)


pre = ops.build_plane_block_preconditioner(
    plane, shape, inverse=False, place=place, max_factor_bytes=100000
)
assert all(a.sharding.spec[0] == "z" for a in pre.blocks)
assert np.any(np.asarray(pre.blocks[1])[:, 0] != 0)
solver = SimpleNamespace(
    plane_major=True,
    plane_preconditioner=pre,
    maxiter=5,
    restart=16,
    tol=1e-11,
    require_converged=True,
)


def solve(b):
    return ops.PerpLaplacianInverseSolver._gmres_flat(
        solver, apply, b, jnp.zeros_like(b)
    )[0]


run = st._jit_with_array_arguments(solve, rhs, place=place)
for block in pre.blocks:
    assert any(
        a.shape == block.shape
        and a.dtype == block.dtype
        and a.sharding.is_equivalent_to(block.sharding, block.ndim)
        for a in run.args[0]
    )
x = run(rhs)
y = jax.grad(lambda b: jnp.vdot(seed, run(b)))(rhs)
for a in (x, y):
    assert a.sharding.is_equivalent_to(rhs.sharding, 3)
basis = np.eye(24).reshape(24, *shape)
matrix = (
    (
        weights * np.flip(basis, 1)
        + 0.1 * np.roll(basis, 1, 2)
        + 0.05 * np.roll(basis, 1, 3)
    )
    .reshape(24, 24)
    .T
)
for a, op, b in ((x, matrix, rhs), (y, matrix.T, seed)):
    ref = np.linalg.solve(op, np.asarray(b).ravel())
    np.testing.assert_allclose(a.ravel(), ref, atol=1e-10, rtol=1e-10)
d = place(np.cos(0.3 * index))
fd = jnp.vdot(seed, run(rhs + 1e-4 * d) - run(rhs - 1e-4 * d)) / 2e-4
np.testing.assert_allclose(jnp.vdot(y, d), fd, atol=1e-8, rtol=1e-8)
"""
    subprocess.run([sys.executable, "-c", case], env=env, timeout=120, check=True)
