"""Run output checksums and solver checkpoint identity."""

import hashlib
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

from .._hashing import sha256_file as digest


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def peak_rss():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n")
        stream.flush()
        # Callers rename this file into place; without fsync a crash can publish it empty.
        os.fsync(stream.fileno())


# Listing and hashing a product tree wait on the file system for each file, so both are spread over threads.
HASH_THREADS = 32
HASH_BATCH = 256


def _scan(directory):
    files, folders = [], []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                folders.append(entry.path)
            elif entry.is_file():
                files.append(entry.path)
    return files, folders


def _files_below(directory, pool):
    """Files below a directory; links to files count, linked directories are not entered."""
    files, pending = [], [pool.submit(_scan, directory)]
    while pending:
        found, folders = pending.pop().result()
        files.extend(found)
        pending.extend(pool.submit(_scan, folder) for folder in folders)
    return files


def _digests(paths):
    return [digest(path) for path in paths]


def file_receipts(products):
    files = set()
    with ThreadPoolExecutor(HASH_THREADS) as pool:
        for value in products:
            path = Path(value).resolve(strict=True)
            if path.is_dir():
                files.update(_files_below(str(path), pool))
            else:
                files.add(str(path))
        ordered = sorted(files, key=lambda name: name.split(os.sep))
        batches = [ordered[lo:lo + HASH_BATCH] for lo in range(0, len(ordered), HASH_BATCH)]
        return dict(zip(ordered, chain.from_iterable(pool.map(_digests, batches))))


def code_files(name, recorded=()):
    sources = {path.resolve() for path in (BACKEND_ROOT / "case").glob("*.py")}
    for source in set(recorded):
        path = (BACKEND_ROOT / source).resolve()
        if not path.is_relative_to(BACKEND_ROOT):
            raise ValueError(f"Code source is outside the backend: {source}")
        sources.add(path)
    return {path.relative_to(BACKEND_ROOT).as_posix(): digest(path) for path in sorted(sources)}


def worker_code_files(stage_name):
    """Snapshot the loaded modules and explicit sources used by the worker."""
    package = __package__.rsplit(".", 1)[0]
    sources = set()
    for name, module in tuple(sys.modules.items()):
        if name == package or name.startswith(package + "."):
            if filename := getattr(module, "__file__", None):
                path = Path(filename).resolve()
                if path.is_relative_to(BACKEND_ROOT):
                    sources.add(path.relative_to(BACKEND_ROOT).as_posix())
    return code_files(stage_name, sources)


def code_identity(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def verify_code(name, identity):
    files = identity["code_files"]
    recorded = identity["code_sha256"]
    if recorded != code_identity(files):
        raise ValueError("code identity changed")
    current = code_files(name, files)
    if files != current:
        if name == "mms_run":
            from ...runtime._mms_checkpoint_compat import accepts_reporting_parent

            if accepts_reporting_parent(BACKEND_ROOT, recorded, files, current, code_identity):
                return
        raise ValueError("code identity changed")
