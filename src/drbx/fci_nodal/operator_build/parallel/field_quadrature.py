"""Sharded magnetic evaluations and quadrature over independent cells and wall fans."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import roots_legendre

from .polygon_quadrature import _mapped, cross, curved_coordinates
from ._rays import merge_extrema


class FieldQuadrature:
    def __init__(self, evaluator, geometry, resolution, mesh):
        self.mesh = mesh
        self.devices = mesh.size if mesh is not None else 1
        self.table = evaluator.table
        self.evaluator = evaluator
        self.resolution = resolution
        self.sectors = jnp.asarray(geometry.sectors('plane'))
        self.face_kernel = _mapped(self._faces, mesh)
        self.metric_kernel = _mapped(self._metric, mesh)
        self.flux_kernel = _mapped(self.table.flux_density, mesh)
        self.wall_kernel = _mapped(self._wall, mesh)
        self.cell_kernel = lru_cache(maxsize=5)(self._make_cell_kernel)
        self.transport_kernel = _mapped(self._transport, mesh)

    @staticmethod
    def blocks(kernel, width, *args):
        for start in range(0, len(args[0]), width):
            n = min(width, len(args[0]) - start)
            parts = [np.pad(a[start:start+n], ((0, width-n),) + ((0,0),)*(a.ndim-1),
                            mode='edge') for a in args]
            yield jax.tree.map(lambda a: np.asarray(a)[:n], kernel(*parts))

    def _metric(self, q):
        coords = q.at[:, 1:].set(q[:, 1:] % (2*jnp.pi))
        pos, mat, field, norm = self.evaluator._evaluate(coords)
        jac = jnp.linalg.det(mat)
        valid = (jnp.isfinite(pos).all(1) & jnp.isfinite(mat).all((1, 2)) &
                 jnp.isfinite(field).all(1) & jnp.isfinite(norm) & (norm > 0) & (jac > 0))
        return field, norm, jac, valid

    def metric(self, ev, points):
        blocks = list(self.blocks(self.metric_kernel, self.devices * 128, np.asarray(points)))
        if not blocks:
            return dict(B=np.empty((0, 3)), M=np.empty(0), J=np.empty(0), b=np.empty((0, 3)))
        b, mag, jac, valid = (np.concatenate(c) for c in zip(*blocks))
        if not valid.all():
            raise ValueError('Invalid continuous geometry/field')
        merge_extrema(ev, (b[:, 2].min(), b[:, 2].max(), points[:, 0].max()))
        return dict(B=b, M=mag, J=jac, b=b / mag[:,None])

    def owner_metric(self, points):
        """Evaluate changed wall rows on the table mesh and return them to their owner."""
        owner = points.device
        width = self.devices * 128
        outputs = []
        for start in range(0, len(points), width):
            batch = points[start:start + width]
            padded = jnp.pad(batch, ((0, width - len(batch)), (0, 0)), mode='edge')
            if self.mesh is not None:
                partition = jax.sharding.PartitionSpec(self.mesh.axis_names[0])
                padded = jax.device_put(padded, jax.sharding.NamedSharding(self.mesh, partition))
            result = self.metric_kernel(padded)
            outputs.append(tuple(jax.device_put(a, owner)[:len(batch)] for a in result))
        return tuple(jnp.concatenate(column) for column in zip(*outputs))

    def flux(self, points):
        blocks = list(self.blocks(self.flux_kernel, self.devices * 256, np.asarray(points)))
        return np.concatenate(blocks) if blocks else np.empty((0, 3))

    def _faces(self, rows, values, diag, source_ids, maps, arcs, parents, constants):
        """Convert accepted both-sided intersections directly to interpolation rows."""
        eta, owner_lo, owner_hi = constants[0]
        idx = jnp.where(source_ids >= 0, source_ids, jnp.iinfo(source_ids.dtype).max)
        order = jnp.argsort(idx)
        parent = order[jnp.searchsorted(idx[order],rows[:,0]).clip(0,len(order)-1)]
        valid_rows = jnp.arange(len(rows)) < diag[0,0]

        def chunk(inputs):
            owner, value, src, take = inputs
            bary, pt = value[:,1:4], value[:,4:]
            q = jnp.stack((jnp.clip(jnp.linalg.norm(pt,axis=1),1e-10,1-1e-10),
                           jnp.arctan2(pt[:,1],pt[:,0]) % (2*jnp.pi),jnp.full(len(pt),eta)),axis=1)
            q = jnp.where(take[:,None],q,jnp.array([.5,0.,0.]))
            b, mag, jac, ok = self._metric(q)
            flux = value[:,0]*jnp.abs(jac*b[:,2])/q[:,0]
            foot = jnp.einsum('ij,ijsk->isk',bary,maps[src]).reshape(len(pt),4)
            ell = jnp.einsum('ij,ij->i',bary,arcs[src].sum(-1))
            data = jnp.column_stack((owner[:,1]+owner_lo,owner[:,2]+owner_hi,q,foot,ell,flux/mag))
            return data, flux, parents[src], jnp.array([jnp.min(jnp.where(take,b[:,2],jnp.inf)),
                jnp.max(jnp.where(take,b[:,2],-jnp.inf)),jnp.max(jnp.where(take,q[:,0],0.)),
                jnp.all(ok | ~take)])

        batch = min(64,len(rows))
        args = (rows.reshape(-1,batch,4),values.reshape(-1,batch,6),parent.reshape(-1,batch),
                valid_rows.reshape(-1,batch))
        faces, flux, parent_ids, ext = jax.lax.map(chunk,args)
        return (faces.reshape(-1,11), flux.ravel(), parent_ids.ravel(),
                jnp.array([[ext[:,0].min(),ext[:,1].max(),ext[:,2].max(),ext[:,3].min()]]))

    def _make_cell_kernel(self, order):
        x, w = roots_legendre(order)
        x, w = jnp.asarray((x + 1) / 2), jnp.asarray(w / 2)

        def integrate(cells):
            r0, r1, t0, t1, eta = cells.T
            dr, dt = r1-r0, t1-t0
            theta = (t0[:,None] + dt[:,None]*x) % (2*jnp.pi)
            phi = jnp.broadcast_to(eta[:,None], theta.shape)

            def row(i, total):
                r = jnp.broadcast_to((r0 + dr*x[i])[:,None], theta.shape)
                q = jnp.stack((r,theta,phi), axis=-1)
                b = self.table.flux_density(q)[..., 2]
                return total + w[i] * (b @ w)

            total = jax.lax.fori_loop(0, order, row, jnp.zeros(len(cells), jnp.float64))
            return total * dr * dt

        return _mapped(integrate, self.mesh)

    def cell_flux(self, cells, eta, order):
        data = np.column_stack((cells, np.full(len(cells), eta)))
        return np.concatenate(list(self.blocks(self.cell_kernel(order), self.devices*4, data)))

    def _wall(self, triangles, etas, barycentric, weights):
        # Each local fan carries its own integration rule, so the work axis
        # partitions complete independent integrals.
        ref = jnp.einsum('tqv,tvd->tqd', barycentric, triangles)
        xy, jacobian = curved_coordinates(ref, self.sectors, self.resolution)
        radius = jnp.linalg.norm(xy, axis=2)
        q = jnp.stack((jnp.clip(radius, 1e-10, 1-1e-10),
                       jnp.arctan2(xy[...,1],xy[...,0]) % (2*jnp.pi),
                       jnp.broadcast_to(etas[:,None], radius.shape)), axis=-1)
        field, _, jac, valid = self._metric(q.reshape(-1,3))
        beta = field[:,2].reshape(radius.shape)
        density = jnp.abs(jac.reshape(radius.shape)*beta) / radius
        det = cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        flux = det * jnp.sum(density*jacobian*weights, axis=1)
        return flux, jnp.stack((beta.min(1),beta.max(1),q[...,0].max(1)),axis=1), valid.reshape(radius.shape).all(1)

    def wall_flux(self, triangles, eta, barycentric, weights):
        n = len(triangles)
        broadcast = lambda a: np.broadcast_to(a, (n,)+a.shape)
        results = list(self.blocks(self.wall_kernel, self.devices*8, triangles, np.full(n, eta),
                                   broadcast(barycentric), broadcast(weights)))
        values, ext, valid = (np.concatenate(a) for a in zip(*results))
        if not valid.all():
            raise ValueError('Invalid continuous geometry/field')
        return values, (ext[:,0].min(), ext[:,1].max(), ext[:,2].max())

    def _transport(self, q):
        # Match the existing fourth-order symmetric flux-divergence stencil.
        b, _, jac, valid = self._metric(q)
        beta_min, beta_max, max_u = b[:, 2], b[:, 2], q[:, 0]
        eps = 2.5e-5
        weights = jnp.array([1., -8., 8., -1.]) / (12*eps)
        offsets = jnp.array([-2., -1., 1., 2.]) * eps
        def sample(i, state):
            value, valid, lo, hi, umax = state
            axis, k = i // 4, i % 4
            coords = q.at[:, axis].add(offsets[k])
            field, _, det, ok = self._metric(coords)
            return (value + weights[k]*det*field[:,axis], valid & ok,
                    jnp.minimum(lo, field[:,2]), jnp.maximum(hi, field[:,2]), jnp.maximum(umax, coords[:,0]))
        div, valid, lo, hi, umax = jax.lax.fori_loop(0, 12, sample,
            (jnp.zeros_like(jac), valid, beta_min, beta_max, max_u))
        return div / jac / b[:,2], jnp.stack((lo,hi,umax),axis=1), valid

    def transport(self, points):
        results = list(self.blocks(self.transport_kernel, self.devices*64, points))
        values, ext, valid = (np.concatenate(a) for a in zip(*results))
        if not valid.all():
            raise ValueError('Invalid geometry in wall transport')
        merge_extrema(self.evaluator, (ext[:,0].min(),ext[:,1].max(),ext[:,2].max()))
        return values
