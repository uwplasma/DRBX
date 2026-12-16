"""Retain source-plane faces once and route wall rows by their destination plane."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ...geometry_build.indexed import RowBlocks


class PeriodicPolygonFaces(RowBlocks):
    """Canonical source-strip rows followed by virtual rotated field periods."""

    def __init__(self, blocks, context):
        super().__init__(blocks, 11)
        self.source_rows = self.shape[0]
        self.shape = (self.source_rows * context.copies, 11)
        self.period_angle = context.period_angle
        self.nodes = context.gu.P
        self.planes = context.NP * context.copies
        self.source_planes = context.NP

    def pieces(self, ids):
        periods, local = np.divmod(ids, max(self.source_rows, 1))
        for period in np.unique(periods):
            pos = np.flatnonzero(periods == period)
            for subset, rows in super().pieces(local[pos]):
                owners = rows[:, :2].astype(jnp.int64)
                owners = (owners + int(period) * self.source_planes * self.nodes) % (self.planes * self.nodes)
                angle = (rows[:, 4] + int(period)*self.period_angle) % (2*jnp.pi)
                yield pos[subset], rows.at[:, :2].set(owners).at[:, 4].set(angle)


@dataclass
class WallPiece:
    source: int
    ids: jax.Array
    rows: jax.Array
    flux: jax.Array
    side: jax.Array
    flag: jax.Array


def bind(context):
    n, nplanes, copies = context.N, context.NP, context.copies
    planes = nplanes * copies
    nodes = context.gu.P
    arrays = context.out / 'arrays'
    base = context.root / 'base_polygon' / 'arrays'
    devices = tuple(context.mesh.devices.flat) if context.mesh is not None else (jax.local_devices()[0],)

    @jax.jit
    def fluxes(owner, side, value):
        shape = (nodes*nplanes, 2)
        return jnp.zeros(shape, dtype=value.dtype).at[owner % shape[0], side].add(value)

    def main():
        units = [context.load(arrays / f'geometry_N{n}_{k}') for k in range(nplanes)]
        source_faces = []
        wall_offsets = np.r_[0, np.cumsum([len(unit['wall']) for unit in units])]
        by_owner = [[] for _ in range(planes)]
        totals = {name: np.zeros((nplanes*nodes,2)) for name in ('face','midpoint','seeded')}
        total_flux = 0.
        for k, unit in enumerate(units):
            original = context.load(base / f'geometry_{k}')
            mapping = unit['old_face_index']
            kept = mapping >= 0
            assert bool(jnp.array_equal(unit['faces'][kept], original['faces'][mapping[kept]]))
            for name in ('wall', 'wall_flux'):
                assert np.array_equal(unit[name][unit['wall_kind'] == 2],
                                      original[name][original['wall_kind'] == 2])
            device = devices[k % len(devices)]
            faces = jax.device_put(unit['faces'], device)
            source_faces.append(faces)
            face_flux = jax.device_put(unit['face_flux'], device)
            for j,s in ((0,1),(1,0)):
                totals['face'] += np.asarray(fluxes(faces[:,j].astype(jnp.int64),s,face_flux))

            wall, psi, side, kind = (unit[name] for name in ('wall','wall_flux','wall_side','wall_kind'))
            for v, name in ((1,'midpoint'),(2,'seeded')):
                mask = kind == v
                totals[name] += np.asarray(fluxes(jax.device_put(wall[mask,0].astype(int),device),
                    jax.device_put((side[mask]+1)//2,device), jax.device_put(psi[mask],device)))
            total_flux += np.sum(psi[kind < 3])
            # Route each wall row only to the plane with its solve/merge group.
            owner_plane = wall[:,0].astype(int) // nodes
            for plane in np.unique(owner_plane):
                local = np.flatnonzero(owner_plane == plane)
                src_rows = jax.device_put(wall[local],device)
                src_ids = local + wall_offsets[k]
                for period in range(copies):
                    dest = (plane + period*nplanes) % planes
                    target = devices[dest % len(devices)]
                    rows = jax.device_put(src_rows,target)
                    owner = rows[:,0].astype(jnp.int64) % nodes + dest*nodes
                    rows = rows.at[:,0].set(owner).at[:,3].set((rows[:,3]+period*context.period_angle) % context.TAU)
                    by_owner[dest].append(WallPiece(k+period*nplanes,
                        jax.device_put(src_ids+period*wall_offsets[-1],target),rows,jax.device_put(psi[local],target),
                        jax.device_put(side[local],target),jax.device_put(unit['grazing_flag'][local],target)))

        faces = PeriodicPolygonFaces(source_faces,context)
        context.dump(arrays / f'polygon_geometry_N{n}',dict(faces=faces))
        context.dump(arrays / f'routed_wall_N{n}',by_owner)
        context.dump(arrays / f'joint_flux_N{n}',dict(
            **{key:x.reshape(nplanes,nodes,2) for key,x in totals.items()}, total=copies*total_flux))
        context.log(f"N{n} assembled {len(faces)} faces and {copies*wall_offsets[-1]} wall rows")

    return {'main': main}
