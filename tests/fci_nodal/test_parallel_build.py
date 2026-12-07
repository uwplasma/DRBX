"""Small checks of Q construction with synthetic geometry."""
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from drbx.fci_nodal.evaluators.metric_evaluator import MetricEvaluator
from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec, EtaFilterTable
from drbx.fci_nodal.evaluators.exact_plane_metric import ExactPlaneMetricEvaluator
from drbx.fci_nodal.evaluators.jax_metric_evaluator import JaxMetricEvaluator
from drbx.fci_nodal.evaluators.spline_scalar_potential import SplineScalarPotentialEvaluator
from drbx.fci_nodal.operator_build.parallel import ParallelBuildOptions
from drbx.fci_nodal.evaluators.magnetic_field import Evaluator
from drbx.fci_nodal.operators.parallel.geometry_io import Layout
from drbx.fci_nodal.operator_build.parallel.jump_records import select
from drbx.fci_nodal.operator_build.parallel.weights import WallExpandedBlockFit
from drbx.fci_nodal.operators.parallel.weights import FitTable


def torus_metric(options):
    u = np.linspace(0., 1., 4)
    theta = np.arange(8) * (2*np.pi/8)
    eta = np.arange(4) * (2*np.pi/(4*options.field_periods))
    U, T, E = np.meshgrid(u, theta, eta, indexing='ij')
    R = 2. + .25*U*np.cos(T)
    positions = np.stack((R*np.cos(E), R*np.sin(E), -.25*U*np.sin(T)), axis=-1)
    metric = MetricEvaluator(u, theta, eta, positions, nfp=options.field_periods,
                             topology='toroidal', radial_degree=2, poloidal_modes=1, toroidal_modes=0)
    base = metric.to_cache_payload(prefix='metric_evaluator_')
    for evaluator in (MetricEvaluator, JaxMetricEvaluator):
        with pytest.raises(ValueError, match='must describe exact level-set planes'):
            evaluator.from_cache_payload(base, prefix='metric_evaluator_')
    # Zero periodic coefficients give eta = phi exactly for this synthetic map.
    spline = SplineScalarPotentialEvaluator(
        np.zeros((9, 90, 9)), G=1., R_lo=.5, h_R=.5, Z_lo=-1., h_Z=.5, nfp=options.field_periods,
    )
    exact = ExactPlaneMetricEvaluator(metric, spline)
    return exact


def test_options_and_filter_table(tmp_path):
    opts = ParallelBuildOptions()
    assert (opts.resolution, opts.eta_planes, opts.symmetry, opts.field_periods) == (16, 16, 'nfp', 4)
    assert opts.symmetry_period_planes == 4
    assert replace(opts, symmetry='none').symmetry_period_planes == opts.eta_planes
    for change, message in [
        ({'symmetry': 'invalid'}, "symmetry must be"),
        ({'field_periods': 0}, "eta_planes must be divisible"),
        ({'field_periods': 3}, "eta_planes must be divisible"),
        ({'eta_planes': 15}, "eta_planes must be divisible"),
    ]:
        with pytest.raises(ValueError, match=message):
            _ = replace(opts, **change).symmetry_period_planes

    metric = torus_metric(opts)
    spec = EtaFilterSpec()
    u = np.linspace(0., 1., 5)
    flux = np.zeros((len(u), 8, spec.n_coefficients, 3))
    flux[..., 0, 2] = np.maximum(u, 1e-6)[:, None]
    evaluator = Evaluator.from_objects(metric, EtaFilterTable(flux, spec, u_max=1.))
    assert evaluator.filter_spec == spec


def replicated_table(opts):
    radial = np.linspace(.3, .9, 5)
    theta = np.arange(8) * (2*np.pi/8)
    rings = np.repeat(np.arange(len(radial)), len(theta))
    node_u = radial[rings]
    node_theta = np.tile(theta, len(radial))
    nodes_per_plane = len(node_u)
    offsets = np.arange(opts.eta_planes+1) * nodes_per_plane
    period = opts.symmetry_period_planes
    layout = Layout(opts.resolution, opts.eta_planes, offsets[-1], offsets,
                    period, node_u, node_theta, rings)
    allowed = np.ones((period, nodes_per_plane), dtype=bool)
    trace = [(plane, int(i)) for plane in range(period) for i in np.flatnonzero(rings == rings.max())]
    reconstruction = WallExpandedBlockFit(layout, allowed, opts.support_widths, opts.expand_widths,
                                    trace_owners=trace)
    owners = np.arange(layout.nodes)
    return FitTable(reconstruction, owners), reconstruction.xy


def test_owner_fit_reproduces_cubic(tmp_path):
    opts = replace(ParallelBuildOptions(), resolution=8, eta_planes=4, field_periods=2)
    fits, xy = replicated_table(opts)
    owners = np.array([0, 14, 32, fits.P+5, 3*fits.P+25])
    feet = xy[owners % fits.P] + np.array([[.02, -.04], [-.03, .01], [-.05, .02],
                                         [.025, .03], [-.02, -.025]])
    rows = fits.rows(owners, feet, fits.layout.nodes)
    nodes = np.tile(xy, (fits.layout.eta_planes, 1))
    for total in range(4):
        for a in range(total+1):
            b = total-a
            nodal = nodes[:, 0]**a * nodes[:, 1]**b
            expected = feet[:, 0]**a * feet[:, 1]**b
            np.testing.assert_allclose(rows@nodal, expected, rtol=0., atol=128*np.finfo(float).eps)


def test_cubature_coordinates_preserve_reference_bits_before_elimination():
    import jax
    from drbx.fci_nodal.operator_build.parallel.jump_records import _cartesian_on_shards

    # Sub-ulp angular changes at a core splice can change the null vector sign
    # and the surviving physical sites, even with exact quadratic moments.
    radius = np.array([.029516083995577747,.029361680626665054,.02772480084851307,
                       .02803716073761333,.02533519654052632,.026017721011263])
    angle = np.array([5.8867117998799205,5.886691951328835,5.942462950670148,
                      6.005855022006715,6.020385953574299,6.0978134039209175])
    rows = np.stack((radius,angle,np.arange(1.,7.)),axis=-1)
    xy,w = _cartesian_on_shards(rows,None,jax.local_devices()[0])
    np.testing.assert_array_equal(xy,np.column_stack((radius*np.cos(angle),radius*np.sin(angle))))
    np.testing.assert_array_equal(w,rows[:,2])


def test_pair_cubature_preserves_quadratic_moments():
    xy = np.array([(x, y) for x in (-.5, 0., .5) for y in (-.25, 0., .25)])
    weights = np.arange(1, len(xy)+1, dtype=float)/64
    x, y = xy.T
    expected_basis = np.vstack([np.ones(len(xy)), y, x, y*y, x*y, x*x])
    faces = np.zeros((len(xy), 11))
    faces[:, 2] = np.linalg.norm(xy, axis=1)
    faces[:, 3] = np.arctan2(y, x)
    faces[:, 10] = weights
    selected, reduced, pairs = select(faces, np.zeros((len(xy), 4), np.int64),
                                      np.arange(len(xy)), 2)
    assert pairs == 1
    assert 0 < len(selected) <= len(expected_basis)
    assert len(np.unique(selected)) == len(selected)
    assert np.all((selected >= 0) & (selected < len(xy)))
    assert np.all(reduced > 0)
    np.testing.assert_allclose(expected_basis[:, selected]@reduced, expected_basis@weights,
                               rtol=0., atol=64*np.finfo(float).eps)


@pytest.mark.parametrize("face_period", [1, 3])
def test_projected_face_rows_preserve_periodic_operators_and_mass(face_period):
    from types import SimpleNamespace

    from drbx.fci_nodal.build_mesh import build_mesh
    from drbx.fci_nodal.case.budget import BuildBudget
    from drbx.fci_nodal.operator_build.parallel.face_projection import face_matrices

    planes, width = 3, 4
    layout = SimpleNamespace(P=width, N=2, period_nodes=width,
                             eta_planes=planes, nodes=planes*width)
    ids = np.arange(width)
    table = SimpleNamespace(layout=layout, P=width, N=layout.N, width=2,
                            ncol=np.full(width,2), center=np.zeros((width,2)),
                            ids=np.column_stack((ids, (ids+1)%width)), index=ids,
                            C=np.zeros((width,9,1)))
    table.C[:,0,0] = .25
    faces = []
    for plane in range(planes):
        part = np.zeros((width,11))
        part[:,0] = plane*width+ids
        part[:,1] = (plane+1)%planes*width+(ids+1)%width
        part[:,5],part[:,7] = .1*ids, .15*(ids+1)
        part[:,9],part[:,10] = 1.+ids, .4*ids+.1
        faces.append(part)
    faces = np.vstack(faces)
    geom = SimpleNamespace(face_period_planes=face_period, take=lambda name, at: faces[at])
    routes = [np.arange(p*width,(p+1)*width) for p in range(planes)]
    with build_mesh(1):
        owners, h = face_matrices(geom,layout,table,routes,[0,1,3],BuildBudget(32<<20),0)
    interpolants = []
    for side,pos in enumerate((5,7)):
        keys = faces[:,side].astype(np.int64)
        phi = table.C[keys%width,0,0] * faces[:,pos]*layout.N
        cols = keys[:,None]//width*width + table.ids[keys%width]
        rows = np.zeros((len(faces), layout.nodes))
        np.put_along_axis(rows, cols,np.column_stack((1.-phi,phi)),axis=1)
        interpolants.append(rows)
    left,right = interpolants
    average = (left+right)*.5
    gradient = (right-left)/faces[:,9,None]
    measure = faces[:,9]*faces[:,10]
    for i, expected in enumerate((average.T @ (measure[:,None]*gradient),
                                  gradient.T @ (measure[:,None]*gradient))):
        matrix = sparse.vstack([m for owner in owners for _,_,m in owner[i].windows()])
        assert matrix.has_sorted_indices
        np.testing.assert_allclose(matrix.toarray(),expected,atol=2e-15)
    np.testing.assert_allclose(np.concatenate(h.chunks),average.T@measure,atol=2e-15)


def test_none_fit_bank_equals_unfolded_nfp(tmp_path):
    opts = replace(ParallelBuildOptions(), resolution=8, eta_planes=6, field_periods=3)
    folded, _ = replicated_table(opts)
    full, _ = replicated_table(replace(opts, symmetry='none'))
    small, large = folded.bank(), full.bank()
    period, repetitions = int(small['period_nodes']), opts.field_periods
    index = np.arange(full.layout.nodes)
    repeats = np.arange(repetitions)
    expected_bank = dict(
        keys=np.concatenate([small['keys']+p*period for p in repeats]),
        index=np.concatenate([small['index']+p*len(small['keys']) for p in repeats]),
        indptr=np.r_[np.concatenate([small['indptr'][:-1]+p*len(small['indices']) for p in repeats]),
                     repetitions*len(small['indices'])],
        indices=np.tile(small['indices'], repetitions),
        plane_offsets=small['plane_offsets'],
        period_nodes=repetitions*period,
    )
    folded_rows = small['index'][index % period]
    for name, expected in expected_bank.items():
        np.testing.assert_array_equal(large[name], expected, err_msg=name)
        assert np.asarray(large[name]).tobytes() == np.asarray(expected).tobytes(), name
    for name in ('ids', 'ncol', 'C', 'Vt', 'center'):
        expected = getattr(folded, name)[folded_rows]
        actual = getattr(full, name)[large['index'][index]]
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
        assert actual.tobytes() == expected.tobytes(), name

def test_q_router_budgets_the_full_canonical_index_before_allocating():
    from types import SimpleNamespace
    from drbx.fci_nodal.operator_build.parallel.memory import build_parallel

    geometry = SimpleNamespace(shape=lambda _: (1_000_000, 11), wall=np.empty((0, 10)))
    with pytest.raises(MemoryError, match="Face routing"):
        build_parallel(ParallelBuildOptions(resolution=16, eta_planes=16),
                       geometry, None, (0, 16), memory_budget_bytes=4 << 20)


@pytest.mark.parametrize("fallback", [False, True])
def test_wall_build_routes_saved_cubic_values_and_can_release_them(monkeypatch, fallback):
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from drbx.fci_nodal.operator_build.parallel import memory

    layout = SimpleNamespace(P=2, nodes=4)
    rows = np.zeros((4, 10))
    rows[:, 0] = [2, 0, 3, 1]
    rows[:, 1:4] = np.arange(12).reshape(4, 3) / 8
    rows[:, 4] = [.12, .25, .34, .49]
    rows[:, 6:9] = 1.
    planes = rows[:, 0].astype(int) // layout.P
    geometry = SimpleNamespace(take=lambda name, ids: jnp.asarray(rows[ids]))
    table = SimpleNamespace(width=2)
    device = jax.local_devices()[0]
    seen = []
    evaluations = []

    def evaluate(table, owners, feet):
        evaluations.append(np.asarray(feet))
        coeff = jnp.column_stack((jnp.zeros(len(feet)), feet[:, 0]))
        return coeff, np.tile([0, 1], (len(feet), 1)), np.ones((len(feet), 2), bool)

    def factor(table, layout, plane, walls, area, h0, budget, retained, *, count, values):
        seen.append((plane, values is not None))
        if fallback and plane == 1 and values is not None:
            raise MemoryError("fixture constrained the second solve")
        if values is None:
            values = evaluate(table, walls[:, 0], walls[:, 4:6])[0]
        np.testing.assert_array_equal(values[:, 0], np.zeros(count))
        np.testing.assert_array_equal(values[:, 1], rows[planes == plane, 4])
        return jax.device_put(h0, device), None, None

    monkeypatch.setattr(memory, "evaluate_rows", evaluate)
    monkeypatch.setattr(memory, "wall_area", lambda ev, layout, rows: jnp.ones(len(rows)))
    monkeypatch.setattr(memory, "wall_factor", factor)
    budget = SimpleNamespace(limit=1 << 24, remaining=lambda stage: 1 << 24,
                             require=lambda size, stage, retained: None)
    result = memory._walls(geometry, table, layout, None, 0, 2, planes, jnp.ones(4), budget, 0)
    np.testing.assert_array_equal(result["wall_ids"], np.arange(4))
    np.testing.assert_array_equal(result["wall_reference"], rows[:, :4])
    assert result["wall_reference"].dtype == np.float64
    assert seen == [(0, True), (1, True)] + ([(1, False)] if fallback else [])
    assert len(evaluations) == (2 if fallback else 1)


def test_wall_reference_coordinates_count_toward_the_build_budget(monkeypatch):
    from types import SimpleNamespace
    from drbx.fci_nodal.case.budget import BuildBudget
    from drbx.fci_nodal.operator_build.parallel.memory import _walls

    table = SimpleNamespace(width=2)
    planes = np.array([0, 1, 0])
    workspace = 224 * table.width + 4096
    # This owner holds two wall rows, each with four float64 coordinates.
    budget = BuildBudget(workspace + 2 * 4 * 8 - 1)
    monkeypatch.setattr(budget, "remaining", lambda stage: budget.limit)
    with pytest.raises(MemoryError, match="Wall observations and MMS coordinates"):
        _walls(None, table, None, None, 0, 1, planes, None, budget, 0)


def test_quadrature_budget_keeps_interleaved_pairs_together():
    from types import SimpleNamespace
    from drbx.fci_nodal.operator_build.parallel.memory import _pair_batches

    pairs = np.tile(np.arange(10), 5)
    faces = np.zeros((len(pairs), 11))
    faces[:, 0] = pairs
    geometry = {"faces": faces, "face_splice_provenance": np.zeros(len(pairs), np.uint8)}
    reader = SimpleNamespace(take=lambda name, ids: geometry[name][ids])
    budget = SimpleNamespace(limit=8192, remaining=lambda stage:8192,
                             require=lambda size, stage, retained: None)
    batches = list(_pair_batches(reader, SimpleNamespace(N=16), np.arange(len(faces)), budget, 0))
    assert len(batches) > 1
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), np.arange(len(faces)))
    for pair in np.unique(pairs):
        group, = [batch for batch in batches if pair in pairs[batch]]
        np.testing.assert_array_equal(group[pairs[group] == pair], np.flatnonzero(pairs == pair))
