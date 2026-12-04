"""Wall observation rows and the ratio of foot and hit areas."""
import numpy as np
from scipy import sparse


def wall_batch(evaluator, table, layout, wall, begin, count):
    flux = wall[:, 6]
    hits = wall[:, 1:4]
    owners = wall[:, 0].astype(np.int64)
    feet = layout.landing(owners, wall[:, 4:6])
    delta = feet - hits
    delta[:, 1:] = (delta[:, 1:] + np.pi) % (2 * np.pi) - np.pi
    _, magnitude_at_hit, _, _ = evaluator(hits)
    _, magnitude_midway, _, _ = evaluator(hits + 0.5 * delta)
    derivative = evaluator.volume_derivatives(hits + 0.25 * delta)
    exponent = derivative["divB"] / derivative["B"][:, 2] * 0.5 * delta[:, 2]
    foot_area = flux * magnitude_at_hit * np.exp(exponent) / magnitude_midway
    _, weights, columns, active = table.evaluate(owners, wall[:, 4:6])
    active &= weights != 0
    rows = np.broadcast_to(np.arange(len(wall))[:, None], weights.shape)
    observation = sparse.csr_matrix((weights[active], (rows[active], columns[active] - begin)),
                                    shape=(len(wall), count))
    return observation, foot_area / flux
