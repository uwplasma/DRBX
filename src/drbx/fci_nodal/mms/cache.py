"""Place manufactured values on the distributed runtime mesh."""
import jax
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
from ..drb.owner_route_store import addressable, replicate

def place_mms_rows(resolution, rows):
    """Place the freshly evaluated manufactured fields on their owning devices."""
    q, p_walls = resolution.q, resolution.p_walls
    local = addressable(q.mesh)
    first_owner = local[0][0]

    def place(key):
        if key in ('amplitude','uses_nonlinear_manufactured_potential','current_coefficient','uses_grounded_wall_potential'):
            first = np.asarray(rows[first_owner][key])
            if any(not np.array_equal(first, row[key]) for row in rows.values()):
                raise ValueError('Prepared scalar differs across owners')
            return (jax.device_put(first,NamedSharding(q.mesh,P())) if len(local)==q.mesh.size
                    else replicate(q.mesh,first))
        if key == 'surface_samples':
            from ..drb.owner_load import _plane_layout
            layout = _plane_layout(resolution.slabs, resolution.wall_grid.wall_per_plane*16, owners=tuple(rows))
            neutral = np.array([1,1,1,0,0,0,0,0,0,0,0])
        elif key in ('g','parallel_wall_flux_base'):
            layout, neutral = q.walls, ([1,1,1,0,0,0] if key=='g' else 0.)
        elif key == 'perpendicular_wall_flux_base':
            layout, neutral = p_walls, 0.
        else:
            layout, neutral = q.nodes, (1. if key in ('B','jac') else 0.)
        return jax.tree.map(lambda *a:layout.put(dict(zip(rows,a,strict=True)),q.mesh,neutral),
                            *(row[key] for row in rows.values()))
    return {key:place(key) for key in rows[first_owner]}
