"""JAX clipping of convex barycentric polygons in original vertex order."""

def cross(left, right):
    import jax
    a = jax.lax.optimization_barrier(left[..., 0] * right[..., 1])
    b = jax.lax.optimization_barrier(left[..., 1] * right[..., 0])
    return jax.lax.optimization_barrier(a - b)


def flat_moment(poly, count, xy):
    """Signed fan area and barycentre of the valid polygon vertices."""
    import jax.numpy as jnp

    points = poly @ xy
    weights = cross(points[1:-1] - points[0], points[2:] - points[0]) * .5
    weights = jnp.where(jnp.arange(1, len(poly) - 1) < count - 1, weights, 0.)
    area = weights.sum()
    bary = ((poly[0] + poly[1:-1] + poly[2:]) * weights[:, None]).sum(0)
    return area, bary / (3 * jnp.where(area != 0, area, 1.))


def clip_polygon(poly, count, land, quad, quad_count, xy):
    """Clip a barycentric polygon to a tile in the mapped plane, preserving order."""
    import jax
    import jax.numpy as jnp

    capacity = len(poly)
    slots = jnp.arange(capacity)

    def clip_edge(edge, carry):
        vertices, n, overflow = carry
        a = quad[edge]
        b = quad[jnp.where(edge + 1 < quad_count, edge + 1, 0)]
        weights = cross(b - a, land - a)
        values = vertices @ weights
        # A vertex within rounding of the edge is on it, whether or not the compiler fuses the products.
        values = jnp.where(jnp.abs(values) <= 1e-15 * (jnp.abs(vertices) @ jnp.abs(weights)), 0., values)
        prev = jnp.where(slots == 0, jnp.maximum(0, n - 1), slots - 1)
        v0, v1 = values[prev], values
        inside = v1 >= 0
        crossing = (v0 >= 0) != inside
        first = jax.lax.optimization_barrier(v1[:, None] * vertices[prev])
        second = jax.lax.optimization_barrier(v0[:, None] * vertices)
        delta = jax.lax.optimization_barrier(first - second)
        intersections = delta / jnp.where(crossing, v1 - v0, 1.)[:, None]
        pairs = jnp.stack((intersections, vertices), axis=1).reshape(-1, 3)
        valid = ((slots < n)[:, None] & jnp.stack((crossing, inside), axis=1)).ravel()
        size = jnp.sum(valid)
        pick = jnp.nonzero(valid, size=capacity, fill_value=2 * capacity)[0]
        out = pairs.at[pick].get(mode='fill', fill_value=0.)
        return out, jnp.where(size >= 3, jnp.minimum(size, capacity), 0), overflow | (size > capacity)

    vertices, n, overflow = jax.lax.fori_loop(0, quad_count, clip_edge, (poly, count, jnp.array(False)))
    area, bary = flat_moment(vertices, n, xy)
    return vertices, n, jnp.where((n >= 3) & (area > 1e-18), area, 0.), bary, overflow
