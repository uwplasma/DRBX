"""Collect node outputs in canonical order for external comparisons."""
import numpy as np


def owner_rows(directory):
    shards = sorted(directory.glob('owner[0-9][0-9][0-9][0-9]'))
    ids, state, rhs, forced = [], [], [], []
    for shard in shards:
        ids.append(np.load(shard/'node_ids.npy', allow_pickle=False))
        state.append(np.load(shard/'nodal_state.npy', allow_pickle=False))
        with np.load(shard/'static_rhs.npz', allow_pickle=False) as saved:
            rhs.append(saved['rhs'])
            forced.append(saved['rhs_manufactured'])
    ids = np.concatenate(ids)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange(len(ids))):
        raise ValueError('Owner state must cover each canonical node exactly once')
    return {key: np.concatenate(parts)[order]
            for key, parts in (('step_3', state), ('rhs', rhs), ('rhs_manufactured', forced))}
