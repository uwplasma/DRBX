"""Radial Gauss slices for the spline fit, with one global coefficient vector."""

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np


class SplineRows:
    """Pack actual data and penalty rows locally. Only coefficient adjoints reduce."""

    def __init__(self, system, mesh):
        self.system = system
        self.mesh = mesh
        self.work = P(mesh.axis_names[0])
        self.sharding = NamedSharding(mesh,self.work)
        devices = mesh.size
        self.rsize = (system.nRg + devices - 1) // devices
        # Interleave radial planes to distribute edge and central vessel masks.
        self.order = np.arange(devices*self.rsize).reshape(self.rsize,devices).T.ravel()

        def mapping(mask):
            local = self.radial_host(mask).reshape(devices,-1)
            width = max(1,int(np.max(local.sum(1))))
            ids = np.zeros((devices,width),np.int32)
            valid = np.zeros((devices,width),bool)
            for k,m in enumerate(local):
                ix = np.flatnonzero(m)
                ids[k,:len(ix)] = ix
                valid[k,:len(ix)] = True
            return ids, valid

        di, dv = mapping(system._dm)
        pi, pv = mapping(system._pm)
        self.dwidth, self.pwidth = di.shape[1],pi.shape[1]
        # Map the packed RHS and diagnostic samples from canonical Gauss row ID.
        data_ord = np.zeros(system._dm.shape,dtype=np.int32)
        data_ord.ravel()[system.d_glob] = np.arange(system.Nd,dtype=np.int32)
        self.ordinal = np.take_along_axis(self.radial_host(data_ord).reshape(devices,-1),di,axis=1)
        self.data_valid = dv
        self.di,self.dv,self.pi,self.pv = (jax.device_put(a,self.sharding) for a in (di,dv,pi,pv))

    def bind_scale(self):
        system, mesh = self.system, self.mesh
        basis = np.asarray(system.RS).reshape(5,system.nRg,system.nRf).transpose(1,0,2)
        self.basis = self.radial(basis)
        gcol = np.where(self.data_valid,np.asarray(system.gcol)[self.ordinal],0.)
        self.gcol = jax.device_put(gcol,self.sharding)
        specs = (self.work,)*6
        self.forward = jax.jit(jax.shard_map(self._forward,mesh=mesh,in_specs=(P(),*specs),
                               out_specs=self.work,check_vma=False))
        self.transpose = jax.jit(jax.shard_map(self._transpose,mesh=mesh,in_specs=(self.work,*specs),
                                 out_specs=P(),check_vma=False))

    def radial_host(self,a):
        host = np.asarray(a)
        padded = np.pad(host,((0,len(self.order)-len(host)),)+((0,0),)*(host.ndim-1))
        return padded[self.order]

    def radial(self,a):
        return jax.device_put(self.radial_host(a),self.sharding)

    def _forward(self,x,basis,di,dv,pi,pv,gcol):
        rs = basis.transpose(1,0,2).reshape(-1,self.system.nRf)
        data = self.system.grid_forward(x,rs)
        take = lambda y: jnp.where(dv,y.ravel()[di],0.)
        return jnp.concatenate((take(data[0]),take(data[1])+x[-1]*gcol,
                                take(data[2]),jnp.where(pv,data[3].ravel()[pi],0.)),axis=1)

    def _transpose(self,y,basis,di,dv,pi,pv,gcol):
        s = self.system
        rs = basis.transpose(1,0,2).reshape(-1,s.nRf)
        shape = (len(basis),s.nPg,s.nZg)
        def scatter(values,indices,valid):
            # Padded entries go out of bounds so a real zero-index row is retained.
            size = np.prod(shape)
            where = jnp.where(valid.ravel(),indices.ravel(),size)
            return jnp.zeros(size,y.dtype).at[where].set(values.ravel(),mode='drop').reshape(shape)
        d = self.dwidth
        y1,y2,y3,yp = y[:,:d],y[:,d:2*d],y[:,2*d:3*d],y[:,3*d:]
        local = s.grid_transpose(scatter(y1,di,dv),scatter(y2,di,dv),scatter(y3,di,dv),
                                 scatter(yp,pi,pv),rs.T,jnp.sum(y2*gcol))
        return jax.lax.psum(local,self.mesh.axis_names[0])

    def matvec(self,x):
        return self.forward(x,self.basis,self.di,self.dv,self.pi,self.pv,self.gcol)

    def rmatvec(self,y):
        return self.transpose(y,self.basis,self.di,self.dv,self.pi,self.pv,self.gcol)

    def rhs(self,weighted):
        data = np.where(self.data_valid[...,None], weighted[self.ordinal],0.)
        packed = np.concatenate((data[:,:,0],data[:,:,1],data[:,:,2],
                                 np.zeros((self.mesh.size,self.pwidth))),axis=1)
        return jax.device_put(packed,self.sharding)

    def sample_coils(self, field):
        """Sample cylindrical field and Gauss weights directly in the solver's row order."""
        from .build_coil_field import BuildCoilField

        s = self.system
        coils = BuildCoilField(field, self.mesh)
        width = min(self.dwidth, max(64, 4096 // self.mesh.size))
        ids = jax.device_put(s.d_glob[self.ordinal], self.sharding)
        axes = tuple(jnp.asarray(v) for v in (s.Rg, s.Pg, s.Zg, s._sR, s._sP, s._sZ))

        @jax.jit
        def coordinates(block):
            ir, rem = jnp.divmod(block, s.nPg * s.nZg)
            ip, iz = jnp.divmod(rem, s.nZg)
            points = jnp.stack((axes[0][ir], axes[1][ip], axes[2][iz]), axis=-1)
            weight = axes[3][ir] * axes[4][ip] * axes[5][iz]
            return points.reshape(-1, 3), weight

        fields, weights = [], []
        for start in range(0, self.dwidth, width):
            block = ids[:, start:start + width]
            valid = block.shape[1]
            padded = jnp.pad(block, ((0, 0), (0, width-valid)), mode='edge')
            points, weight = coordinates(padded)
            value = coils.evaluate_cylindrical(points).reshape(self.mesh.size, width, 3)
            fields.append(value.block_until_ready()[:, :valid])
            weights.append(weight[:, :valid])
        return jnp.concatenate(fields, axis=1), jnp.concatenate(weights, axis=1)

    def normalized_rhs(self, field, weight):
        axis, = self.mesh.axis_names
        count = self.system.Nd

        def median(values, mask):
            norms = jnp.linalg.norm(values, axis=-1)
            finite = jax.lax.pmin(jnp.all(~mask | jnp.isfinite(norms)).astype(jnp.int32), axis)
            local = jnp.sort(jnp.where(mask, norms, jnp.inf).ravel())
            # Positive IEEE floats have the same order as their unsigned bit patterns.
            # Binary-search both central ranks with one global count per probe.
            rank = jnp.array([(count - 1) // 2, count // 2])
            lower = jnp.zeros(2, jnp.uint64)
            upper = jnp.full(2, jnp.float64(jnp.inf).view(jnp.uint64))

            def probe(_, bounds):
                left, right = bounds
                mid = left + (right - left) // 2
                found = jnp.searchsorted(local, mid.view(jnp.float64), side='right')
                enough = jax.lax.psum(found, axis) > rank
                return jnp.where(enough, left, mid + 1), jnp.where(enough, mid, right)

            bits, _ = jax.lax.fori_loop(0, 63, probe, (lower, upper))
            return bits.view(jnp.float64).mean(), finite

        scale, finite = jax.jit(jax.shard_map(median, mesh=self.mesh, in_specs=self.work,
            out_specs=(P(), P()), check_vma=False))(field, self.dv)
        if not bool(finite):
            raise ValueError("bfield returned non-finite values at the fit data points")
        values = jnp.where(self.dv[..., None], (weight / scale)[..., None] * field, 0.)
        zero_penalty = jnp.zeros_like(self.pv, dtype=values.dtype)
        packed = jnp.concatenate((*[values[:, :, k] for k in range(3)], zero_penalty), axis=1)
        return float(scale), packed

    def angle_stats(self,sample):
        s, d = self.system,self.dwidth
        if sample is None:
            valid = self.dv
            count = s.Nd
        else:
            valid = jax.device_put(self.data_valid & np.isin(self.ordinal,sample),self.sharding)
            count = len(sample)
        def vectors(y):
            return jnp.stack((y[:,:d],y[:,d:2*d],y[:,2*d:3*d]),axis=-1)
        target = vectors(s.b)

        @jax.jit
        def measure(x):
            field = vectors(self.matvec(x))
            gn = field/jnp.where(valid,jnp.linalg.norm(field,axis=-1),1.)[...,None]
            bn = target/jnp.where(valid,jnp.linalg.norm(target,axis=-1),1.)[...,None]
            angle = jnp.where(valid,jnp.linalg.norm(jnp.cross(gn,bn),axis=-1) /
                              jnp.maximum(jnp.abs((gn*bn).sum(-1)),1e-300),0.)
            return jnp.sqrt(jnp.sum(angle**2)/count),angle.max()
        return measure
