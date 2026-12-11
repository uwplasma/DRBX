"""Evaluate observations from the cubic polynomial of each integration step."""
import numpy as np
from scipy.special import roots_legendre


def sample(z, fraction):
    if "midpoint" in z and np.isscalar(fraction) and fraction == .5:
        return z["midpoint"]
    count = len(z["seed"])
    steps = z["history"].shape[1]
    t = np.broadcast_to(fraction, (count,)) * steps
    i = np.minimum(t.astype(int), steps - 1)
    s = t - i
    c = z["history"][np.arange(count), i]
    return np.einsum("ni,nij->nj", np.column_stack((np.ones(count), s, s*s, s*s*s)), c)


_WALL_NODES = (roots_legendre(8)[0] + 1) / 2


def observations(frame, *, wall_quadrature):
    if "history" not in frame:
        return frame
    result = {name: value for name, value in frame.items() if name != "history"}
    result["midpoint"] = sample(frame, .5)
    if wall_quadrature:
        # Only hits enter wall transport. Give every inactive ray a finite
        # sampling fraction so padded/non-hit rows never index the history.
        hit = frame["hit"]
        extent = np.zeros(len(hit))
        change = (frame["wall"][hit, 2] - frame["seed"][hit, 2] + np.pi) % (2*np.pi) - np.pi
        extent[hit] = abs(change) / abs(frame["delta"][hit])
        result["wall_samples"] = np.stack([sample(frame, extent*t) for t in _WALL_NODES], axis=1)
    return result
