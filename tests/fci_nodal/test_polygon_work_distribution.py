"""Check ordered sharded polygon intersections and wall quadrature."""
from types import SimpleNamespace

import jax
import numpy as np

from drbx.fci_nodal.geometry_build.clipping_primitives import area_centroid, inpoly
from drbx.fci_nodal.operator_build.parallel import _polygon_kernels as polygon
from drbx.fci_nodal.operator_build.parallel.polygon_quadrature import PolygonQuadrature
from drbx.fci_nodal.options import PolygonBuildOptions


def _reference_rows(shared, ids, products, reach):
    quads, owners, *_ = shared.arc_tiles()
    result = []
    for i in ids:
        xy, maps = products['xy'][i], products['maps'][i]
        for l, ql in enumerate(quads):
            lp = inpoly(np.eye(3), maps[:, int(reach == 2)], ql)
            if len(lp) < 3:
                continue
            landed = (([owners[l], owners[r]], inpoly(lp, maps[:, 1], qr)) for r, qr in enumerate(quads))
            for owner, vertices in landed if reach == 0 else (([owners[l]], lp),):
                if area_centroid(vertices, xy)[0] > 1e-16:
                    a, b, pt = shared.moment(xy, vertices, 'half')
                    result.append((i, tuple(owner), a, b, polygon.seeds(pt[None], .5)[0], vertices))
    return result


def _without_repeated_vertices(vertices):
    # A clipped vertex on an edge can appear twice without changing the polygon.
    distinct = []
    for vertex in vertices:
        if not distinct or not np.allclose(vertex, distinct[-1], rtol=0., atol=1e-13):
            distinct.append(vertex)
    if len(distinct) > 1 and np.allclose(distinct[0], distinct[-1], rtol=0., atol=1e-13):
        distinct.pop()
    return np.asarray(distinct)


def test_polygon_mesh_keeps_triangle_moments_and_overlap_order():
    options = PolygonBuildOptions(resolution=16)
    shared = polygon.bind(options, None)
    xy = np.array([[[.87, .032], [.99, .033], [.98, .17]],
                   [[.92, .121], [.96, .122], [.94, .19]]])
    products = dict(xy=xy, maps=np.repeat(xy[:, :, None, :], 2, axis=2))
    mesh = jax.sharding.Mesh(np.asarray(jax.local_devices()[:2]), ('work',))
    route = PolygonQuadrature(shared, options.resolution, mesh)
    ids = np.array([1, 0])
    for c in range(4):
        moments, rows = next(route.triangle_chunks(c, ids, products, .5))
        for i, values in zip(ids, moments, strict=True):
            for v, expected in zip(values, shared.moment(xy[i], np.eye(3), 'half'), strict=True):
                np.testing.assert_allclose(v, expected, atol=1e-14)
        refs = _reference_rows(shared, ids, products, c) if c != 3 else []
        for row, expected in zip(rows, refs, strict=True):
            assert row[:2] == expected[:2]
            for v, ref in zip(row[2:-1], expected[2:-1], strict=True):
                np.testing.assert_allclose(v, ref, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(_without_repeated_vertices(row[-1]),
                                       _without_repeated_vertices(expected[-1]),
                                       rtol=1e-12, atol=1e-13)


def test_source_moment_keeps_original_outer_ring_cutoff():
    shared = polygon.bind(PolygonBuildOptions(resolution=16), None)
    quad = PolygonQuadrature(shared, 16, None)
    theta = np.pi / 64 + np.array([-.001, 0., .001])
    radii = np.array([.937, .9374, .937])
    triangle = radii[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
    expected = shared.moment(triangle, np.eye(3))
    curved = shared.moment(triangle, np.eye(3), 'half')
    assert abs(expected[0] - curved[0]) > 1e-10
    moments, _ = next(quad.triangle_chunks(3, [0], {'xy': triangle[None]}, .5))
    for value, ref in zip(next(moments), expected, strict=True):
        np.testing.assert_allclose(value, ref, rtol=3e-13, atol=1e-15)


def test_candidate_and_output_overflow_replay_in_canonical_order():
    options = PolygonBuildOptions(resolution=16)
    shared = polygon.bind(options, None)
    q = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    # Every source triangle hits more tiles than the initial query capacity.
    # Their combined rows exceed the initial per-shard output allocation too.
    tiles = [q] * 35
    bounds = SimpleNamespace(bb0=np.tile(q.min(0), (35, 1)), bb1=np.tile(q.max(0), (35, 1)))
    shared.arc_tiles = lambda: (tiles, np.arange(35), bounds)
    route = PolygonQuadrature(shared, 16, None)
    xy = np.tile(np.array([[.2,.1], [.4,.1], [.3,.2]]), (32, 1, 1))
    products = dict(xy=xy, maps=np.repeat(xy[:, :, None, :], 2, axis=2))
    _, rows = next(route.triangle_chunks(1, range(32), products, None))
    assert [(i, o[0]) for i, o, *_ in rows] == [(i, j) for i in range(32) for j in range(35)]


def test_refinement_patches_wall_rows_and_refreshes_a_new_ray_lookup():
    from pathlib import PurePosixPath

    from drbx.fci_nodal.operator_build.parallel._classes import PLANE_WALL_STEM, REACH_OUTPUT_STEMS
    from drbx.fci_nodal.operator_build.parallel._rays import lookup_key
    from drbx.fci_nodal.operator_build.parallel._repair import seeds
    from drbx.fci_nodal.operator_build.parallel.driver import PolygonState
    from drbx.fci_nodal.operator_build.parallel.geometry_plane import bind

    state = PolygonState()
    out = PurePosixPath('polygon')
    calls = []
    rays = {}
    eta, hop = .3, .6

    def cross(a, b):
        return a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]

    def integrals(fans, eta, bary, weights):
        calls.extend(fans[:, 0, 0])
        return fans[:, 0, 0] * eta, (1., 2., 1.)

    def lookup(seed, delta):
        return rays.get(lookup_key(seed, delta))

    def metric(ev, q):
        return dict(M=1 + q[:, 1], B=np.ones_like(q))

    def moments(fans, kind):
        return np.ones(len(fans)), np.full((len(fans), 3), 1/3), fans.mean(axis=1)

    def sides(sign, radial, owners):
        fans = np.array([[[x, .1], [x+.01, .12], [x, .13]] for x in radial])
        state.save(out / f'arrays/{PLANE_WALL_STEM}_0_{sign}', fans=fans, owner=owners,
                   fanrow=np.arange(len(owners)), hitell=np.ones((len(owners), 3)),
                   wallhit=np.broadcast_to([1., .2, .3], (len(owners), 3, 3)))
        return fans

    evaluator = SimpleNamespace(beta_min=np.inf, beta_max=-np.inf, max_u=0.)
    cells = np.array([[.8, .9, 0., 1.], [.9, 1., 0., 1.]])
    context = SimpleNamespace(
        N=16, TAU=2*np.pi, HOP=hop, out=out, evaluator=evaluator, mesh=None,
        gu=SimpleNamespace(build=lambda: (None, cells), cross=cross, P=2),
        Lookup=lambda: SimpleNamespace(ray=lookup), has_ray=lambda q, delta: lookup(q, delta) is not None,
        load=state.load, save=state.save, dump=state.__setitem__, report=state.__getitem__,
        log=lambda _: None, discard=state.discard, seeds=seeds, triangle_chunks=lambda *a, **k: (),
        triangle_moments=moments, metric_chunks=metric, field=SimpleNamespace(wall_flux=integrals),
        wall_block_size=24, BQ8=np.full((1, 3), 1/3), WQ8=np.ones(1))
    for stem, *_ in REACH_OUTPUT_STEMS.values():
        state.save(out / f'arrays/{stem}_0', xy=[])
    backward = sides(-1, [.5, .6], [0, 1])
    sides(1, [.7], [1])
    build, update = bind(context)
    build(0)
    geometry = out / 'arrays/geometry_0'
    validation = out / 'plane_data/interpolation_0'
    original_faces = state[geometry]['faces']
    assert [r['owner'] for r in state[validation]] == [0, 1, 1]
    assert not any(r['barycentre_cached'] for r in state[validation])

    sides(-1, [.6, .51, .52], [1, 0, 0])
    key = lookup_key(seeds(backward[1].mean(axis=0)[None], eta)[0], -.5*hop)
    rays[key] = dict(hit=True, wall=np.array([1., 1.5, .3]), wall_length=2.)
    state[out / 'refinement_0'] = dict(units=[
        dict(side=-1, found_rows=2, replaced_rows=np.array([0]))])
    calls.clear()
    update(0)
    assert calls == [.6, .51, .52]
    assert state[geometry]['faces'] is original_faces
    rows, records = state[geometry], state[validation]
    assert [(r['side'], r['owner']) for r in records] == [(-1, 1), (-1, 0), (-1, 0), (1, 1)]
    assert records[0]['used_traced_barycentre']
    assert rows['wall'][0, 8] == 2.

    build(0)
    for name, column in rows.items():
        np.testing.assert_array_equal(column, state[geometry][name])
    assert records == state[validation]


def test_sharded_wall_flux_matches_serial_and_order16_reference():
    import jax
    import jax.numpy as jnp
    import pytest
    from scipy.special import roots_legendre
    from drbx.fci_nodal.geometry_build.trace_evaluator import Evaluator
    from drbx.fci_nodal.operator_build.parallel.field_quadrature import FieldQuadrature

    devices = jax.local_devices(backend='cpu')[:2]
    if len(devices) < 2:
        pytest.skip('Requires two CPU devices on the ray mesh')

    def evaluate(points):
        radial = points[:, 0]
        beta = radial * jnp.exp(radial)
        field = jnp.stack((jnp.zeros_like(beta), jnp.zeros_like(beta), beta), axis=1)
        return points, jnp.broadcast_to(jnp.eye(3), (len(beta), 3, 3)), field, beta

    field = Evaluator()
    field._evaluate = jax.jit(evaluate)
    field.beta_min, field.beta_max, field.max_u = np.inf, -np.inf, 0.
    field.table = SimpleNamespace(flux_density=lambda q: evaluate(q)[2])
    mesh = jax.sharding.Mesh(np.array(devices), ('work',))
    options = PolygonBuildOptions()
    shared = polygon.bind(options, None)
    x, w = roots_legendre(8)
    u = (x[:, None] + 1.) / 2.
    v = u.T
    bary = np.stack(np.broadcast_arrays(1.-u, u*(1.-v), u*v), axis=-1).reshape(-1, 3)
    weights = (w[:, None] * w[None, :] * u / 4.).ravel()
    tri = np.array([[.44,.02], [.51,.04], [.47,.09]])
    fans = tri + np.linspace(0.,.2,53)[:, None, None]
    sharded = FieldQuadrature(field, shared, options.resolution, mesh)
    single = FieldQuadrature(field, shared, options.resolution, None)
    actual, extrema = sharded.wall_flux(fans, .75, bary, weights)
    expected, local = single.wall_flux(fans, .75, bary, weights)
    # The manufactured field has J=1 and B^eta/r=exp(r).
    from drbx.fci_nodal.geometry_build.clipping_primitives import cross
    xy = shared.BQ @ fans
    reference = np.exp(np.linalg.norm(xy, axis=-1)) @ shared.WQ
    reference *= cross(fans[:,1]-fans[:,0], fans[:,2]-fans[:,0])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(extrema, local)
    np.testing.assert_allclose(actual, reference, rtol=5e-14, atol=0.)
    assert np.all(actual > 0)


def test_periodic_faces_and_wall_merge_keep_seam_and_row_order():
    from pathlib import PurePosixPath
    import jax.numpy as jnp
    from drbx.fci_nodal.operator_build.parallel import assemble_joint, merge
    from drbx.fci_nodal.operator_build.parallel.driver import PolygonState
    from drbx.fci_nodal.operator_build.parallel.field_quadrature import FieldQuadrature
    from drbx.fci_nodal.operator_build.parallel.polygon_quadrature import _mapped

    n, planes, nodes = 8, 2, 2
    devices = jax.local_devices()[:2]
    mesh = jax.sharding.Mesh(np.asarray(devices), ('work',))
    state = PolygonState()
    root = PurePosixPath()
    out = root/'repaired'
    cells = np.array([[0.,.25,0.,1.],[.25,1.,0.,1.]])
    coefficient = jax.device_put(2., jax.sharding.NamedSharding(mesh,jax.sharding.PartitionSpec()))
    def metric(points):
        field = jnp.ones_like(points)
        return field, jnp.full(len(points),coefficient), jnp.ones(len(points)), jnp.ones(len(points),bool)
    field = object.__new__(FieldQuadrature)
    field.mesh, field.devices, field.metric_kernel = mesh, mesh.size, _mapped(metric, mesh)
    ctx = SimpleNamespace(N=n, NP=planes, copies=2, period_angle=np.pi, TAU=2*np.pi,
                          gu=SimpleNamespace(P=nodes, build=lambda:(None,cells)), mesh=mesh, out=out, root=root,
                          field=field,
                          evaluator=SimpleNamespace(beta_min=np.inf,beta_max=-np.inf,max_u=0.),
                          load=state.load, dump=state.__setitem__, report=state.__getitem__, log=lambda s:None,
                          discard=state.discard, merge_fraction=.1)
    all_faces, all_walls = [], []
    for k in range(planes):
        f = np.array([[k*nodes+i,(k+1)*nodes+i,.2,.3,.5,.1,.2,.3,.4,1.,.8] for i in range(2)])
        # A short endpoint from strip k ends on the next strip's long piece.
        w = np.array([[k*nodes,1.,.2,.5,.3,.4,.5,1.,.5,0.],
                      [(k+1)*nodes,1.,.6,.7,.2,.3,.2,1.,.03,0.]])
        data = dict(faces=f,face_flux=np.ones(2),wall=w,wall_flux=np.array([1.,.4]),
                    wall_side=np.ones(2,dtype=int),wall_kind=np.array([2,1]),grazing_flag=np.zeros(2,bool),
                    old_face_index=np.arange(2))
        state.save(root/'base_polygon'/'arrays'/f'geometry_{k}', **data)
        state.save(out/'arrays'/f'geometry_N{n}_{k}', **data)
        all_faces.append(f); all_walls.append(w)
    assemble_joint.bind(ctx)['main']()
    faces = state[out/'arrays'/f'polygon_geometry_N{n}']['faces']
    assert len(faces) == 8 and sum(len(a) for a in faces.blocks)==4
    unordered = np.array([7,0,4,3,1])
    expected=np.vstack(all_faces*2); expected[4:,:2]+=nodes*planes
    expected[:,:2]%=2*planes*nodes; expected[4:,4]+=np.pi
    actual=np.empty((len(unordered),11))
    for pos, rows in faces.pieces(unordered):
        actual[pos] = np.asarray(rows)
    np.testing.assert_allclose(actual,expected[unordered],atol=1e-15)
    merge.bind(ctx)['main']()
    rows = state[out/'arrays'/f'merged_N{n}_c0.1']['wall']
    result = np.concatenate([np.asarray(b) for b in rows.blocks])
    np.testing.assert_array_equal(result[:,0], [0,2,4,6])
    np.testing.assert_allclose(result[:,6], .7)
    np.testing.assert_allclose(result[:,8], (.5+.4*.03)/1.4)
    assert state[out/f'merge_N{n}']['merged_targets']==4


def test_wall_merge_preserves_target_ties_and_source_order():
    from drbx.fci_nodal.operator_build.parallel import merge

    rows = np.zeros((8, 10))
    rows[:, 0] = [0, 0, 0, 1, 1, 0, 0, 1]
    rows[:, 4] = [0., -1., 1., 0., 0., 0., 0., 0.]
    rows[:, 8] = [.02, .5, .5, .02, .02, .5, .5, .02]
    rows[6, 9] = 1
    side = np.array([1, 1, 1, 1, 1, -1, 1, 1])
    ids = np.array([9, 3, 2, 8, 4, 7, 0, 6])
    targets = merge._targets(rows, side, ids, np.ones(2), np.arange(2), .1)
    np.testing.assert_array_equal(targets, [2, 1, 2, 4, 4, 5, 6, 4])

    flux = np.array([.25, .5, 1., 1e16, 1., .25, .3, 1.])
    _, sums, counts = merge._combine(rows, flux, targets, ids)
    np.testing.assert_array_equal(sums, [0., .5, 1.25, 0., 1e16+2., .25, .3, 0.])
    np.testing.assert_array_equal(counts, [0, 1, 2, 0, 3, 1, 1, 0])


def test_face_intersections_stay_on_the_producing_devices():
    import jax.numpy as jnp
    from drbx.fci_nodal.operator_build.parallel.field_quadrature import FieldQuadrature

    def evaluate(q):
        b=jnp.broadcast_to(jnp.array([0.,0.,2.]),q.shape)
        return q,jnp.broadcast_to(jnp.eye(3),(len(q),3,3)),b,jnp.ones(len(q))*2
    ev=SimpleNamespace(_evaluate=evaluate,table=SimpleNamespace(flux_density=lambda q:evaluate(q)[2]),
                       beta_min=np.inf,beta_max=-np.inf,max_u=0.)
    options=PolygonBuildOptions()
    shared=polygon.bind(options,None)
    mesh=jax.sharding.Mesh(np.asarray(jax.local_devices()[:2]),('work',))
    field=FieldQuadrature(ev,shared,16,mesh)
    quad=PolygonQuadrature(shared,16,mesh)
    xy=np.tile(np.array([[.95,.032],[.966,.033],[.960,.062]]),(35,1,1))
    p=dict(xy=xy,maps=np.repeat(xy[:,:,None,:],2,axis=2),arcs=np.ones((len(xy),3,2)),parent=np.arange(len(xy))+3)
    reference=[row for _,rows in quad.triangle_chunks(0,range(len(xy)),p,.5) for row in rows]
    blocks=[block for _,bs in quad.triangle_chunks(0,range(len(xy)),p,.5,face_field=field,face_frame=(.5,0.,10.)) for block in bs]
    assert all(isinstance(v,jax.Array) for block in blocks for v in block)
    assert len({v.device for v,_,_ in blocks})==mesh.size
    face,flux,parent=(np.concatenate([np.asarray(v) for v in col]) for col in zip(*blocks))
    for a,w,idx,(i,(left,right),area,bary,q,_) in zip(face,flux,parent,reference,strict=True):
        assert idx==p['parent'][i] and a[0]==left and a[1]==right+10
        np.testing.assert_allclose(a[2:5],q,rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose(a[5:9],np.tile(bary@xy[i],2),rtol=1e-13,atol=1e-14)
        np.testing.assert_allclose([a[9],a[10],w],[2.,area/q[0],2*area/q[0]],rtol=1e-13,atol=1e-14)
