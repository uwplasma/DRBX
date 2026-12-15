"""Physical wall rows of the polygon build, saved once so an MMS run does not replay the trace."""
import hashlib
import json
import os
import tempfile
import warnings

import numpy as np

FILE = "wall_rows.npz"
WIDTH = 10  # columns of the merged wall rows (RowBlocks(blocks, 10) in operator_build/parallel/merge.py)


def wall_key(science, digests, fit_digest, build_devices):
    """Hash of every input the wall rows depend on: settings, sources, the fitted field and the build's
    device count (the face selection, and so the rows, changes with it)."""
    encoded = json.dumps([science, digests, fit_digest, int(build_devices)], sort_keys=True, separators=(",", ":"),
                         default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def wall_rows(wall):
    """The wall blocks stacked in order, as the MMS reference reads them."""
    blocks = [np.asarray(block) for block in wall.blocks]
    return np.concatenate(blocks) if blocks else np.empty((0, wall.shape[1]))


def save_wall_rows(tracing, key, rows):
    """Write through a uniquely named file in the same folder, then replace atomically."""
    handle = tempfile.NamedTemporaryFile(dir=tracing, prefix=f"{FILE}.", suffix=".tmp", delete=False)
    try:
        with handle:
            np.savez(handle, key=np.asarray(key), rows=rows)
        os.replace(handle.name, tracing / FILE)
    except BaseException:
        os.unlink(handle.name)
        raise


def try_save_wall_rows(tracing, key, rows):
    """Save, or warn once and go on when the case folder cannot be written (a read-only case)."""
    try:
        save_wall_rows(tracing, key, rows)
    except OSError as error:
        warnings.warn(f"could not save {tracing / FILE} ({error}); later runs will replay the trace again",
                      RuntimeWarning, stacklevel=2)


def _valid(rows, launches):
    return (isinstance(rows, np.ndarray) and rows.dtype.kind == "f" and rows.ndim == 2
            and rows.shape[1] == WIDTH and bool(np.isfinite(rows).all())
            and bool((rows[:, 0] >= 0).all()) and bool((rows[:, 0] < launches).all())
            and bool((rows[:, 0] == np.floor(rows[:, 0])).all()))


def load_wall_rows(tracing, key, launches):
    """The saved rows, or None when the file is missing, unreadable, from other inputs or malformed.

    ``launches`` is the number of launch points (nodes per plane times planes); a row
    launched from outside that range belongs to no owner.
    """
    try:
        with np.load(tracing / FILE, allow_pickle=False) as saved:
            if str(saved["key"]) != key:
                return None
            rows = saved["rows"]
    except Exception:  # noqa: BLE001  (missing, empty, truncated or foreign file: replay instead)
        return None
    return rows if _valid(rows, launches) else None
