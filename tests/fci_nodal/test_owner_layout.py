"""Data-free checks for owner layout, setup, and limiter transport."""

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import pytest
from scipy import sparse

from types import SimpleNamespace

from drbx.fci_nodal.operator_build.perp.memory import PerpendicularGeometry
from drbx.fci_nodal.operator_build.perp.sbp_setup import fill_sbp_setup
from drbx.fci_nodal.drb import afc
from drbx.fci_nodal.mms.cache import place_mms_rows
from drbx.fci_nodal.mms.evolved import StageParameters, manufactured_inputs
from drbx.fci_nodal.mms.evolved import ExactJet
from drbx.fci_nodal.operators.nodal.nodal_layout_specs import build_zernike_core_ring_layout
from drbx.fci_nodal.operators.nodal.sbp_laplacian_plan import LaplacianMetric, build_laplacian_plan
from drbx.fci_nodal.operators.nodal.sbp_laplacian_assembly import global_assembly_data
from drbx.fci_nodal.operators.perp.sbp_owner import SlabLayout, exchange_owner_halo
from drbx.fci_nodal.operators.parallel.owner_products import LocalLayout
from drbx.fci_nodal.operators.parallel.owner_routes import owner_array
from tests.fci_nodal.support.backend import enable_x64


def cpu_mesh(parts):
    devices = jax.devices('cpu')
    if len(devices) < parts:
        pytest.skip(f'Requires {parts} CPU devices on the records mesh')
    return Mesh(np.asarray(devices[:parts]), ('records',))


@pytest.mark.parametrize('planes,parts,edges', [(8,1,(0,8)), (8,2,(0,4,8)), (16,3,(0,6,11,16))])
def test_ceiling_slabs(planes, parts, edges):
    layout = SlabLayout(planes,parts)
    assert layout.edges == edges
    assert layout.capacity == max(np.diff(edges))
    np.testing.assert_array_equal(layout.plane_ids(parts-1,2),
                                  np.arange(edges[-2]-2,edges[-1]+2)%planes)


def test_short_owner_slab_is_rejected():
    with pytest.raises(ValueError, match='four'):
        SlabLayout(10,3)


@pytest.mark.parametrize('parts,planes', [(1,8),(2,8),(3,16)])
def test_periodic_halo_wrap(parts, planes):
    mesh = cpu_mesh(parts)
    layout = SlabLayout(planes,parts)
    pieces = {i:np.pad(layout.plane_ids(i),(0,layout.capacity-count),constant_values=-99)
              for i,count in enumerate(layout.counts)}
    placed = owner_array(mesh,pieces,packed=True)
    for width in (2,3,4):
        exchange = jax.shard_map(lambda a:exchange_owner_halo(a[0],width,layout)[None],
                                 mesh=mesh,in_specs=P('records'),out_specs=P('records'),check_vma=False)
        result = np.asarray(exchange(placed))
        for i,count in enumerate(layout.counts):
            np.testing.assert_array_equal(result[i,:count+2*width],layout.plane_ids(i,width))


def test_owner_perpendicular_setup_matches_full_layout():
    layout = build_zernike_core_ring_layout(16,n_eta=8)
    E, width = layout.n_eta, layout.P
    planes = np.arange(E)[:,None]
    jac = np.broadcast_to(1.+planes/16,(E,width)).copy()
    A = np.eye(3)*jac[...,None,None]
    ginv = np.broadcast_to(np.array([1.,0.,0.]),(E,width,3)).copy()
    leaves = dict(A=A, jac=jac, ginv_u=ginv, h=ginv, B=jac, K=ginv)
    edges = (0, 4, 8)
    slabs = [{name:data[a:b] for name, data in leaves.items()}
             for a, b in zip(edges[:-1], edges[1:])]
    for slab in slabs:
        slab.update(aee_h=np.empty_like(slab['jac']), ge_diag=np.empty_like(slab['jac']))
    setup = fill_sbp_setup(layout, slabs, edges, rings_per_block=2)
    reader = PerpendicularGeometry(layout, edges, slabs, setup, SimpleNamespace(symmetry='none', field_periods=1))
    full = build_laplacian_plan(layout,LaplacianMetric(A,jac,ginv))
    diagonal = global_assembly_data(full)['Ge_diag']
    for owner,(begin,end) in enumerate(zip(reader.edges[:-1],reader.edges[1:])):
        for name, rows in reader.read(owner, leaves=leaves).items():
            np.testing.assert_array_equal(rows,leaves[name][begin:end])
        halo = np.arange(begin-2,end+2)%E
        sbp = reader.read_owner_sbp(owner,edges=reader.edges)
        np.testing.assert_array_equal(sbp.laplacian.A_log,A[halo])
        np.testing.assert_array_equal(sbp.aee_h,full.aee_h[halo])
        np.testing.assert_array_equal(sbp.ge_diag,diagonal[begin:end])
        assert (sbp.tau,sbp.tau_w,sbp.rings_per_block)==(full.tau,full.tau_w,2)


def test_owner_ampere_factors_use_the_owned_laplacian_mass(monkeypatch):
    from drbx.fci_nodal.operators.nodal.nodal_plan import NodalMetric
    from drbx.fci_nodal.operators.perp import sbp_owner as sbp

    layout = build_zernike_core_ring_layout(16)
    slabs = SlabLayout(layout.n_eta, 3)
    owner = 2
    count = slabs.counts[owner]
    width = layout.P
    window = slabs.plane_ids(owner, sbp.PLAN_HALO)
    jac = np.broadcast_to(1. + window[:, None] / 16, (len(window), width))
    owned = jac[sbp.PLAN_HALO:sbp.PLAN_HALO + count]
    zeros = np.zeros((count, width, 3))
    nodal = NodalMetric(zeros, 2. * owned, np.ones_like(owned), zeros)
    laplacian = LaplacianMetric(np.eye(3) * jac[..., None, None], jac)
    data = sbp.OwnerSBPSlice(nodal, laplacian, np.ones_like(jac), 1., 1., np.zeros_like(owned), 2)

    def blocks(*args, **kwargs):
        for k in range(count):
            yield k, k + 1, sparse.eye(width, format="csr") * 2.

    monkeypatch.setattr(sbp, "iter_inplane_blocks", blocks)
    baseline = sbp.build_owner_plan(layout, slabs, owner, data)
    shift = 1836.
    shifted = sbp.build_owner_plan(layout, slabs, owner, data, shift=shift)
    assert baseline.shifted is None
    assert shifted.shifted.meta.E == slabs.capacity
    for a, b in zip(jax.tree.leaves(baseline.factors), jax.tree.leaves(shifted.factors), strict=True):
        np.testing.assert_array_equal(a, b)

    with enable_x64():
        rhs = jnp.ones(slabs.capacity * width)
        solved = sbp.apply_core_schur_preconditioner(shifted.shifted, rhs)
    mass = shifted.laplacian.Hp[sbp.PLAN_HALO:sbp.PLAN_HALO + count] * layout.deta
    np.testing.assert_allclose(np.asarray(solved).reshape(-1, width)[:count],
                               1. / (2. + shift * mass), rtol=3e-14, atol=0.)


def test_cross_owner_limiter_correction():
    mesh = cpu_mesh(2)
    ids = {0:np.array([0,1],np.int32),1:np.array([2,3],np.int32)}
    nodes = LocalLayout(4,2,2,ids)
    K = sparse.csr_matrix([[1.,-2.,1.,0.],[-2.,2.,0.,0.],[1.,0.,1.,-2.],[0.,0.,-2.,2.]])
    empty = np.empty(0,np.int32)
    edges = {0:(np.array([0]),np.array([0]),np.array([2]),np.array([1.])),
             1:(empty,empty,empty,np.empty(0))}
    u = np.array([1.,1.,3.,3.])
    mass = np.ones(4)
    diagonal = np.full(4,2.)
    sharded = lambda a:nodes.put({p:a[idx] for p,idx in ids.items()},mesh)
    owner = afc.build_owner_limiter_graph(mesh,nodes,{p:K[idx] for p,idx in ids.items()},edges,
                                  {p:diagonal[idx] for p,idx in ids.items()})
    single_mesh = cpu_mesh(1)
    single = LocalLayout(4, 4, 1, {0: np.arange(4, dtype=np.int32)})
    single_graph = afc.build_owner_limiter_graph(single_mesh, single, {0: K}, {0: edges[0]},
                                         {0: diagonal})
    # Use one column from a batched sparse product across the owner boundary.
    fields = sharded(np.column_stack((u, u[::-1])))
    stiffness = (owner.K @ fields)[:, :1]
    result = afc.owner_action(owner, sharded(u), 1., sharded(mass), stiffness=stiffness)
    expected = afc.owner_action(single_graph, single.put({0: u}, single_mesh), 1.,
                                single.put({0: mass}, single_mesh))
    assert int(result[2]['wrong_sign_pairs'])==1
    np.testing.assert_array_equal(result[1].ravel(),[2.,0.,-2.,0.])
    for a,b in zip(jax.tree.leaves(result),jax.tree.leaves(expected),strict=True):
        np.testing.assert_array_equal(a,b)


def test_owner_mms_cache_and_stage(tmp_path):
    def jet(value):
        value = np.asarray(value)
        return ExactJet(value,np.zeros(value.shape+(3,)),np.zeros(value.shape+(3,3)),np.zeros_like(value))

    state = np.broadcast_to([1.,1.,1.,0.,0.,0.,0.],(4,7)).copy()
    data = dict(nodal=jet(state),A=jet(np.zeros(4)),g=state[:,:6],
                h=np.broadcast_to([1.,0.,0.],(4,3)),jac=np.ones(4),K=np.zeros((4,3)),B=np.ones(4),
                metric=np.broadcast_to(np.eye(3),(4,3,3)),divA=np.zeros((4,3)),
                ds=np.zeros((4,7)),divb=np.zeros(4),lap=np.zeros((4,6)))
    from types import SimpleNamespace
    mesh = cpu_mesh(1)
    layout = LocalLayout.contiguous((0,4))
    resolution = SimpleNamespace(q=SimpleNamespace(mesh=mesh,nodes=layout,walls=layout),p_walls=layout)
    placed = place_mms_rows(resolution,{0:data})
    params = StageParameters(.00045,jnp.ones(6),jnp.ones(6),1.,1836.,.0027,19.29)
    expected = manufactured_inputs(jnp.array(.001),params,data,psi_mode='phi_plus_tau_pi')
    result = manufactured_inputs(jnp.array(.001),params,placed,psi_mode='phi_plus_tau_pi')
    for a,b in zip(jax.tree.leaves(result),jax.tree.leaves(expected),strict=True):
        np.testing.assert_array_equal(a,b)


def test_exported_wall_traces_match_sbp_on_nonzero_owner():
    from drbx.fci_nodal.case._wall_data import _wall_rows
    from drbx.fci_nodal.operators.nodal.nodal_layout_specs import build_noncubic_zernike_core_ring_layout
    from drbx.fci_nodal.operators.nodal.sbp_laplacian_assembly import LaplacianAssembly

    layout = build_noncubic_zernike_core_ring_layout(16, 24, 8)
    e, p, n = layout.n_eta, layout.P, layout.blocks[-1].N
    jac = np.ones((e, p))
    metric = LaplacianMetric(np.eye(3)*jac[..., None, None], jac)
    assembly = LaplacianAssembly(build_laplacian_plan(layout, metric))
    wall = dict(wall_J=np.ones((4, n)), wall_ginv_u=np.ones((4, n, 3)))
    geom = PerpendicularGeometry(layout, (0, 4, 8), [{}, wall], (1., 1., 1),
                                 SimpleNamespace(symmetry="none", field_periods=1))
    vec = np.ones((4, p, 3))
    with enable_x64():
        _, traces, measure = _wall_rows(geom, 1, layout, dict(b=vec.reshape(-1, 3)),
                                        dict(jac=jac[4:], B=jac[4:], h=vec, K=vec))
    assert measure == assembly.Om[0]
    assert (traces["T"] != assembly.Tw[4*n:]).nnz == 0
    values = np.random.default_rng(286).normal(size=(e*p, 6))
    ring = layout.blocks[-1]
    outer = values[4*p:].reshape(4, p, 6)[:, -ring.m*n:].reshape(4, ring.m, n, 6)
    expected = np.einsum("r,erjf->ejf", ring.radial.tR, outer)
    np.testing.assert_allclose(traces["Tc"] @ values, expected.reshape(-1, 6), atol=1e-14)


@pytest.mark.parametrize("parts, fields", [(1, (0, 1, 2, 5)), (3, (0, 1, 2, 5)), (1, (3, 4)), (3, (3, 4))])
def test_matrix_free_diffusion_on_periodic_slabs(parts, fields):
    from drbx.fci_nodal.drb.owner_operator import _diffusion_energy
    from drbx.fci_nodal.operators.nodal.sbp_laplacian_assembly import LaplacianAssembly
    from drbx.fci_nodal.operators.perp import sbp_owner as sbp

    layout = build_zernike_core_ring_layout(16, n_eta=16)
    e, p = layout.n_eta, layout.P
    mesh, slabs = cpu_mesh(parts), SlabLayout(e, parts)
    rng = np.random.default_rng(405)
    raw = rng.standard_normal((e, p, 3, 3))
    tensor = np.eye(3) + raw.swapaxes(-1, -2) @ raw
    metric = LaplacianMetric(tensor, rng.uniform(1, 2, (e, p)))
    # The shorter owner's unused plane should never enter a neighbour's stencil.
    active = np.concatenate([np.arange(slabs.capacity) < c for c in slabs.counts])
    windows = np.stack([sbp._pad_axis(slabs.plane_ids(i, sbp.PLAN_HALO), slabs.capacity-c)
                        for i, c in enumerate(slabs.counts)])
    values = rng.normal(size=(len(active), p, 6))
    values[~active] = 1.e6
    with enable_x64():
        full = build_laplacian_plan(layout, metric)
        reference = LaplacianAssembly(full).matrix("neumann")
        plans = sbp.window_laplacian_plan(full, windows)
        sh = P("records")
        spec = jax.tree.map(lambda _: P(), plans)
        spec = replace(spec, **{k: sh for k in sbp.PLANE_FIELDS if getattr(plans, k) is not None})

        def local(plan, x):
            plan = jax.tree.map(lambda a, s: a[0] if s else a, plan, spec)

            def positive(u):
                return sbp.laplacian_owner(plan, u, slabs, kinds="neumann", positive=True)

            return _diffusion_energy(x, positive, fields)

        action = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=(spec, sh),
                                        out_specs=sh, check_vma=False))
        actual = np.asarray(action(plans, values)).reshape(len(active), p, len(fields))
        selected = values[..., fields]
        expected = reference @ selected[active].reshape(e*p, len(fields))
        np.testing.assert_array_equal(actual[~active], 0.)
        np.testing.assert_allclose(actual[active].reshape(expected.shape), expected, rtol=2e-12, atol=2e-11)
        assert np.all((actual[active]*selected[active]).sum(axis=(0, 1)) >= 0.)


def test_shift_blocks_streams_one_plane_blocks_and_refuses_wider_ones():
    import scipy.sparse as sp

    from drbx.fci_nodal.operators.perp.sbp_owner import shift_blocks

    taken = []

    def blocks():
        for k in range(3):
            taken.append(k)
            yield k, k + 1, sp.identity(2, format="csr")

    shifted = shift_blocks(blocks(), np.arange(6.0).reshape(3, 2))
    k0, k1, block = next(shifted)
    assert (k0, k1, taken) == (0, 1, [0])
    np.testing.assert_array_equal(block.diagonal(), [1.0, 2.0])
    with pytest.raises(ValueError, match="one plane"):
        next(shift_blocks(iter([(0, 2, sp.identity(4, format="csr"))]), np.ones((2, 2))))


def test_shifted_selection_needs_a_resolution_with_shifted_factors():
    from types import SimpleNamespace

    from drbx.fci_nodal.drb.owner_operator import owner_actions

    switches = SimpleNamespace(require_implemented=lambda: None, flutter="off")
    resolution = SimpleNamespace(plan=SimpleNamespace(ctx=SimpleNamespace(shifted=None)), q=None, slabs=None)
    with pytest.raises(ValueError, match='ampere_preconditioner="shifted"'):
        owner_actions(resolution, switches=switches, ampere_preconditioner="shifted")


def test_radial_wall_projection_on_unequal_owner_slabs():
    from drbx.fci_nodal.drb.owner_operator import _wall_trace, _wall_lift
    from jax.sharding import PartitionSpec as P

    slabs = SlabLayout(16, 3)
    mesh = cpu_mesh(slabs.parts)
    shape, n = (slabs.capacity, 17), 3
    weights = np.array([-.0625, .5625, .5625, -.0625])
    trace = np.pad(np.kron(weights[None, :], np.eye(n)), ((0, 0), (shape[1]-4*n, 0)))
    rng = np.random.default_rng(29)
    field = rng.normal(size=(slabs.parts*shape[0], shape[1]))
    datum = rng.normal(size=(len(field), n))
    gram = np.full_like(datum, weights @ weights)

    def apply(x, d, g):
        lift = lambda z: _wall_lift(z, g, weights, shape, n, slabs)
        return lift(d), x-lift(_wall_trace(x, weights, n))

    sh = P('records')
    lift, projected = jax.shard_map(apply, mesh=mesh, in_specs=(sh,)*3,
                                    out_specs=(sh,sh), check_vma=False)(field, datum, gram)
    active = np.concatenate([np.arange(shape[0]) < count for count in slabs.counts])[:,None]
    np.testing.assert_allclose(lift, active*((datum/gram)@trace), atol=1e-12)
    np.testing.assert_allclose(projected, field-active*((field@trace.T/gram)@trace), atol=1e-12)


def test_shared_face_stencils_preserve_rows_and_adjoint(runtime_module):
    import jax
    import jax.numpy as jnp
    import numpy as np

    pack = runtime_module("operators.parallel.face_stencils").pack_face_stencils
    rng = np.random.default_rng(187)
    # Overlapping node supports, shuffled face order, multiple tiles and partial tiles.
    nodes = np.array([0, 2, 1, 2, 3, 1, 3], np.int32)
    ptr = np.array([0, 2, 5, 7], np.int32)
    codes = rng.permutation(np.repeat(np.arange(3), [69, 43, 28]))
    data = rng.normal(size=np.diff(ptr)[codes].sum())
    matrix = np.zeros((len(codes), 4))
    start = 0
    for row, code in enumerate(codes):
        cols = nodes[ptr[code]:ptr[code+1]]
        matrix[row, cols] = data[start:start+len(cols)]
        start += len(cols)
    op = pack((ptr, nodes), codes, data, *matrix.shape, jax.devices("cpu")[0])
    fields = jnp.asarray(rng.normal(size=(4, 6)))
    flux = jnp.asarray(rng.normal(size=(len(codes), 6)))
    apply = jax.jit(lambda a, x: a @ x)
    deposit = jax.jit(lambda a, y: a.transpose_apply(y))
    np.testing.assert_allclose(apply(op, fields), matrix @ fields, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(deposit(op, flux), matrix.T @ flux, rtol=1e-13, atol=1e-13)
    _, vjp = jax.vjp(lambda x: apply(op, x), fields)
    np.testing.assert_allclose(vjp(flux)[0], deposit(op, flux), rtol=1e-13, atol=1e-13)
    # A case with one face per stencil is smaller in CSR.
    assert pack((ptr, nodes), np.arange(3), data[:7], 3, 4, jax.devices("cpu")[0]) is None


def test_matrix_free_polarization_energy_includes_wall_lift():
    from drbx.fci_nodal.operators.nodal.sbp_laplacian_assembly import LaplacianAssembly
    from drbx.fci_nodal.operators.perp.sbp_laplacian_apply import PLAN_HALO, window_laplacian_plan
    from drbx.fci_nodal.operators.perp.sbp_owner import laplacian_owner

    layout = build_zernike_core_ring_layout(16, n_eta=8)
    e, p = layout.n_eta, layout.P
    slabs = SlabLayout(e, 1)
    rng = np.random.default_rng(421)
    raw = rng.normal(size=(e, p, 3, 3))
    metric = LaplacianMetric(np.eye(3) + raw.swapaxes(-1, -2) @ raw, np.ones((e, p)))
    with enable_x64():
        full = build_laplacian_plan(layout, metric)
        plan = window_laplacian_plan(full, slabs.plane_ids(0, PLAN_HALO))
        reference = LaplacianAssembly(full).matrix("neumann")
        # The second vector is a pure nonzero wall lift. Using Dirichlet
        # penalties inside the lift would change the projected forcing.
        values = rng.normal(size=(e, p, 2))
        values[:, :, 1] = 0.
        n = full.structure.N
        rows = rng.normal(size=(e, n))
        values[:, -4*n:, 1] = (full.t_out[None, -4:, None]*rows[:, None, :]).reshape(e, -1)
        actual = laplacian_owner(plan, jnp.asarray(values), slabs, kinds="neumann", positive=True)
        expected = reference @ values.reshape(-1, 2)
        np.testing.assert_allclose(actual.reshape(-1, 2), expected, rtol=1e-11, atol=1e-10)
