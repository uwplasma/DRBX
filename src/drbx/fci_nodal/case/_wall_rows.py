"""Physical wall rows of the polygon build, saved once so an MMS run does not replay the trace."""
import hashlib
import json
import os

import numpy as np

FILE = "wall_rows.npz"


def wall_key(science, digests, fit_digest):
    """Hash of every input the wall rows depend on: settings, sources and the fitted field."""
    encoded = json.dumps([science, digests, fit_digest], sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def wall_rows(wall):
    """The wall blocks stacked in order, as the MMS reference reads them."""
    blocks = [np.asarray(block) for block in wall.blocks]
    return np.concatenate(blocks) if blocks else np.empty((0, wall.shape[1]))


def save_wall_rows(tracing, key, rows):
    path = tracing / FILE
    partial = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez(partial, key=np.asarray(key), rows=rows)
    os.replace(partial, path)  # several ranks may write the same file


def load_wall_rows(tracing, key):
    """The saved rows, or None when the file is missing, unreadable or built from other inputs."""
    try:
        with np.load(tracing / FILE) as saved:
            return saved["rows"] if str(saved["key"]) == key else None
    except (OSError, KeyError, ValueError):
        return None
