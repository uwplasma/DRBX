"""Build the base polygon geometry and patch refined plane-seeded wall rows."""
from ._rays import merge_extrema
from ._classes import MIDPOINT_WALL_CLASSES, PLANE_WALL_STEM, REACH_CLASSES, REACH_OUTPUT_STEMS
import numpy as np
import time
import jax
import jax.numpy as jnp


def _wall_fan_fluxes(context, fans, eta):
    """Return order-eight magnetic fluxes in triangle order."""
    if not len(fans):
        return np.empty(0)
    block_size = context.wall_block_size
    fluxes = []
    for start in range(0, len(fans), block_size):
        values, extrema = context.field.wall_flux(
            fans[start:start + block_size], eta, context.BQ8, context.WQ8)
        merge_extrema(context.evaluator, extrema)
        fluxes.append(values)
    return np.concatenate(fluxes)


def bind(context):
    N = context.N
    TAU = context.TAU
    HOP = context.HOP
    OUT = context.out
    EVALUATOR = context.evaluator
    gu = context.gu
    Lookup = context.Lookup
    load = context.load
    save = context.save
    dump = context.dump
    log = context.log
    seeds = context.seeds
    triangle_chunks = context.triangle_chunks
    metric_chunks = context.metric_chunks
    cells = gu.build()[1]

    def wall_geometry(cache, k, cls, sg, owner, flux, foot, ell, hits, bary, poly, qref, reacharc=0.):
        angles = hits[:, 1:].copy()
        angles = angles[0] + (angles - angles[0] + np.pi) % TAU - np.pi
        wi = np.r_[1., (bary @ angles) % TAU]
        width = np.array([cells[owner, 3] - cells[owner, 2], HOP])
        span = np.ptp(poly @ angles, axis=0) / width
        trace = cache.ray(qref, sg * .5 * HOP)
        valid = trace is not None and bool(trace['hit'])
        dist = error = None
        if valid:
            trlen = reacharc + float(trace['wall_length'])
            dist = float(np.linalg.norm(((wi[1:] - trace['wall'][1:] + np.pi) % TAU - np.pi) / width))
            error = abs(ell - trlen) / max(trlen, 1e-12)
        flag = bool((span > 1).any() or (valid and dist > .25))
        override = flag and valid
        if override:
            wi = trace['wall'].copy()
            wi[0] = 1.
            ell = trlen
        plane = k if cls != MIDPOINT_WALL_CLASSES[REACH_CLASSES[2]] else k + 1
        record = dict(cls=cls, strip=k, plane=plane, side=sg, owner=int(owner),
                      ring=int(round(cells[owner, 0] * N)), flux=float(flux),
                      vertex_span_theta_cells=float(span[0]), vertex_span_eta_cells=float(span[1]),
                      barycentre_cached=trace is not None, barycentre_hit=valid,
                      wall_distance_cells=dist, relative_ell_error=error, grazing_flag=flag,
                      used_traced_barycentre=override, flagged_without_hit=flag and not valid)
        # Store flux temporarily, then convert to mu in one vectorized field evaluation.
        return np.r_[plane * gu.P + owner, wi, foot, flux, 0., ell, 0.], record

    def seeded_walls(cache, k, sg, clipped, rows=None):
        """Assemble the selected source rows from one plane-seeded wall side."""
        eta = (k + .5) * HOP
        if rows is None:
            fan_ids = slice(None)
        else:
            if not len(rows):
                return
            fan_ids = np.flatnonzero(np.isin(clipped['fanrow'], rows))
        fans = clipped['fans'][fan_ids]
        fluxes = _wall_fan_fluxes(context, fans, eta)
        det = gu.cross(fans[:, 1] - fans[:, 0], fans[:, 2] - fans[:, 0])
        fan_area, fan_bary, fan_point = context.triangle_moments(fans, 'plane')
        valid_fans = np.flatnonzero(det > 2e-18)
        fan_rows = clipped['fanrow'][fan_ids][valid_fans]
        ordered = valid_fans[np.argsort(fan_rows, kind='stable')]
        owners = clipped['owner']
        offsets = np.r_[0, np.cumsum(np.bincount(fan_rows, minlength=len(owners)))]
        for row in (range(len(owners)) if rows is None else rows):
            ids = ordered[offsets[row]:offsets[row + 1]]
            area, barys, points = fan_area[ids], fan_bary[ids], fan_point[ids]
            if not len(area) or sum(area) <= 1e-16:
                continue
            weights = np.array(area) / sum(area)
            foot = weights @ np.asarray(points)
            coeff = (weights[:, None] * np.asarray(barys)).ravel()
            source_fans = ids if rows is None else fan_ids[ids]
            hits = clipped['wallhit'][source_fans].reshape(-1, 3)
            ell = float(coeff @ clipped['hitell'][source_fans].ravel())
            flux = float(fluxes[ids].sum())
            q = seeds(foot[None], eta)[0]
            wall, record = wall_geometry(cache, k, PLANE_WALL_STEM, sg, int(owners[row]), flux,
                                         foot, ell, hits, coeff, np.eye(len(coeff)), q)
            yield row, wall, record, q

    def normalize_wall(walls, validation):
        wall = np.array(walls).reshape(-1, 10)
        met = metric_chunks(EVALUATOR, wall[:, 1:4])
        wall[:, 6] /= met['M']
        wall[:, 7] = np.sign(met['B'][:, 0])
        for r, w in zip(validation, wall):
            r['sg_side_mismatch'] = bool(w[7] != r['side'])
        return wall

    def store_wall(k, geometry, wall, validation, midpoint_parents):
        save(OUT / f'arrays/geometry_{k}', **geometry, wall=wall,
             wall_parent=np.r_[midpoint_parents, np.full(len(wall) - len(midpoint_parents), -1)].astype(int),
             wall_flux=np.asarray([r['flux'] for r in validation]),
             wall_kind=np.asarray([2 if r['cls'] == PLANE_WALL_STEM else 1 for r in validation]),
             wall_side=np.asarray([r['side'] for r in validation]),
             grazing_flag=np.array([r['grazing_flag'] for r in validation]),
             used_traced_barycentre=np.array([r['used_traced_barycentre'] for r in validation]))
        dump(OUT / f'plane_data/interpolation_{k}', validation)

    def main(k):
        path = OUT / f'plane_data/geometry_{k}'
        started = time.time()
        cache = Lookup()
        walls, validation, face_blocks, wall_source = [], [], [], []
        classes = {}
        for c, name in enumerate(REACH_CLASSES):
            p = load(OUT / f'arrays/{REACH_OUTPUT_STEMS[name][0]}_{k}')
            records, areas, points = [], [], []
            face_args = dict(face_field=context.field,
                             face_frame=((k + 1) * HOP, k * gu.P, (k + 1) * gu.P)) if c == 0 else {}
            for moments, rows in triangle_chunks(c, range(len(p['xy'])), p, (k + 1) * HOP, **face_args):
                for area, _, point in moments:
                    areas.append(area)
                    points.append(point)
                (face_blocks if c == 0 else records).extend(rows)
            if points:
                q = seeds(np.asarray(points), (k + 1) * HOP)
                met = metric_chunks(EVALUATOR, q)
                flux = np.asarray(areas) * abs(met['J'] * met['B'][:, 2]) / q[:, 0]
                classes[name] = dict(area=float(sum(areas)), flux=float(sum(flux)), triangles=len(areas))
            else:
                classes[name] = dict(area=0., flux=0., triangles=0)
            if records:
                q = np.array([r[4] for r in records])
                met = metric_chunks(EVALUATOR, q)
                flux = np.array([r[2] for r in records]) * abs(met['J'] * met['B'][:, 2]) / q[:, 0]
                sg = 1 if c == 1 else -1
                reach = 0 if c == 1 else 1
                hit = 1 - reach
                for j, (i, owners, _, bary, q, poly) in enumerate(records):
                    reacharc = float(bary @ p['arcs'][i, :, reach])
                    wall, record = wall_geometry(
                        cache, k, MIDPOINT_WALL_CLASSES[name], sg, int(owners[0]), float(flux[j]),
                        bary @ p['maps'][i, :, reach], reacharc + float(bary @ p['hitell'][i, :, hit]),
                        p['wallhit'][i, :, hit], bary, poly, q, reacharc)
                    walls.append(wall)
                    validation.append(record)
                    wall_source.append(p['parent'][i])
        sources = {}
        for sg in (-1, 1):
            # Refinement rays start at (k + 1/2) HOP. Midpoint wall lookups
            # start at (k + 1) HOP, so only seeded rows can see new exact keys.
            clipped = load(OUT / f'arrays/{PLANE_WALL_STEM}_{k}_{sg}')
            first, source_rows, pending = len(walls), [], []
            for row, wall, record, q in seeded_walls(cache, k, sg, clipped):
                source_rows.append(row)
                pending.append(np.full(3, np.nan) if record['barycentre_cached'] else q)
                walls.append(wall)
                validation.append(record)
            sources[sg] = (first, np.asarray(source_rows, dtype=np.intp), np.asarray(pending).reshape(-1, 3))
        wall = normalize_wall(walls, validation)
        dump(OUT / f'plane_data/wall_sources_{k}', sources)
        device = context.mesh.devices.flat[k % context.mesh.size] if context.mesh is not None else jax.local_devices()[0]
        if face_blocks:
            # Compact fragments, one contiguous plane and its placed copy can coexist.
            context.require(3 * sum(x.nbytes for block in face_blocks for x in block),
                            "base plane face packing")
            faces, fpsi, parents = (
                jax.device_put(np.concatenate(group), device) for group in zip(*face_blocks))
        else:
            faces = jnp.empty((0, 11), device=device)
            fpsi = jnp.empty(0, device=device)
            parents = jnp.empty(0, jnp.int64, device=device)
        store_wall(k, dict(faces=faces, face_flux=fpsi, face_parent=parents), wall, validation, wall_source)
        report = dict(complete=True, plane=k, seconds=time.time() - started, classes=classes,
                      faces=len(faces), wall_rows=len(wall), plane_seeded_wall_flux_order=8)
        dump(path, report)
        log(f'plane {k} geometry complete; {report["seconds"]:.1f}s')

    def update_wall_geometry(k):
        """Patch refined cells and any retained barycentres resolved by the new rays."""
        started = time.time()
        units = {r['side']: r for r in context.report(OUT / f'refinement_{k}')['units']}
        sources_path = OUT / f'plane_data/wall_sources_{k}'
        sources = context.report(sources_path)
        if not units:
            context.discard(sources_path)
            return
        path = OUT / f'plane_data/geometry_{k}'
        before = load(OUT / f'arrays/geometry_{k}')
        old_wall = before['wall']
        old_records = context.report(OUT / f'plane_data/interpolation_{k}')
        midpoint = int(np.count_nonzero(before['wall_kind'] == 1))
        faces = {name: before[name] for name in ('faces', 'face_flux', 'face_parent')}
        cache = Lookup()
        # Retain the preceding midpoint rows, then visit each seeded side in
        # the original order. Refinement appends its replacement rows per side.
        entries = [(old_wall[i], old_records[i]) for i in range(midpoint)]
        changed_walls, changed_records = [], []
        removed_emitted = False
        for sg in (-1, 1):
            unit = units.get(sg)
            first, source_rows, pending = sources[sg]
            if unit is None:
                stop = first + len(source_rows)
                entries.extend(zip(old_wall[first:stop], old_records[first:stop]))
                continue
            removed = unit['replaced_rows']
            clipped = load(OUT / f'arrays/{PLANE_WALL_STEM}_{k}_{sg}')
            new_start = len(clipped['owner']) - unit['found_rows']
            slots, refresh = {}, []
            for i, (old_source, q) in enumerate(zip(source_rows, pending), start=first):
                shift = np.searchsorted(removed, old_source)
                if shift < len(removed) and removed[shift] == old_source:
                    removed_emitted = True
                    continue
                source = old_source - shift
                slots[source] = (old_wall[i], old_records[i])
                if not np.isnan(q[0]) and context.has_ray(q, sg * .5 * HOP):
                    refresh.append(source)
            rows = np.r_[np.asarray(refresh, int), np.arange(new_start, len(clipped['owner']))]
            for row, wall, record, _ in seeded_walls(cache, k, sg, clipped, rows):
                slots[row] = (None, None)
                changed_walls.append(wall)
                changed_records.append(record)
            # Updating a lookup cannot make a previously emitted fan degenerate.
            for row in sorted(slots):
                entries.append(slots[row])
        if removed_emitted or changed_walls:
            normalized = normalize_wall(changed_walls, changed_records)
            changes = iter(zip(normalized, changed_records))
            walls, validation = [], []
            for wall, record in entries:
                if wall is None:
                    wall, record = next(changes)
                walls.append(wall)
                validation.append(record)
            store_wall(k, faces, np.asarray(walls).reshape(-1, 10), validation, before['wall_parent'][:midpoint])
            dump(path, dict(context.report(path), seconds=time.time() - started, wall_rows=len(walls)))
        context.discard(sources_path)
        log(f'plane {k} wall geometry updated; {len(changed_walls)} rows in {time.time()-started:.1f}s')

    return main, update_wall_geometry
