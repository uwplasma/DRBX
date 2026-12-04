"""Expand repaired source-plane geometry into canonical full-torus rows."""

import numpy as np


def bind(context):
    n, nplanes, copies = context.N, context.NP, context.copies
    nodes = context.gu.P
    arrays = context.out / 'arrays'
    base = context.root / 'base_polygon' / 'arrays'

    def expand(points, owners, eta, period):
        ids = points[:, owners].astype(np.int64)
        points[:, owners] = ((ids // nodes + period * nplanes) % n) * nodes + ids % nodes
        points[:, eta] = (points[:, eta] + period * context.period_angle) % context.TAU

    def main():
        units = [context.load(arrays / f'geometry_N{n}_{k}') for k in range(nplanes)]
        fields = ('faces', 'face_flux', 'wall', 'wall_flux', 'wall_side', 'wall_kind', 'grazing_flag')
        for k, unit in enumerate(units):
            original = context.load(base / f'geometry_{k}')
            mapping = unit['old_face_index']
            kept = mapping >= 0
            assert np.array_equal(unit['faces'][kept], original['faces'][mapping[kept]])
            for name in ('wall', 'wall_flux'):
                assert np.array_equal(unit[name][unit['wall_kind'] == 2],
                                      original[name][original['wall_kind'] == 2])

        offsets = {name: np.r_[0, np.cumsum([len(unit[name]) for unit in units])] for name in fields}
        context.require(sum(copies * unit[name].nbytes for unit in units for name in fields),
                        'full-torus face and wall expansion')
        result = {name: np.empty((copies * offsets[name][-1], *units[0][name].shape[1:]),
                                 dtype=np.result_type(*(unit[name] for unit in units))) for name in fields}
        for period in range(copies):
            for k, unit in enumerate(units):
                for name in fields:
                    start, end = offsets[name][k:k+2] + period * offsets[name][-1]
                    dest = result[name][start:end]
                    dest[:] = unit[name]
                    if name == 'faces':
                        expand(dest, slice(0, 2), 4, period)
                    elif name == 'wall':
                        expand(dest, 0, 3, period)

        context.save(arrays / f'polygon_geometry_N{n}', faces=result['faces'])
        context.save(arrays / f'wall_rows_N{n}', wall=result['wall'], psi=result['wall_flux'],
                     side=result['wall_side'], kind=result['wall_kind'], grazing_flag=result['grazing_flag'])
        context.save(arrays / f'face_flux_N{n}', psi=result['face_flux'])
        context.log(f"N{n} assembled {len(result['faces'])} faces and {len(result['wall'])} wall rows")

    return {'main': main}
