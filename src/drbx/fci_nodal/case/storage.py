"""Atomic, owner-addressable NetCDF storage for a built case."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path

from netCDF4 import Dataset
import numpy as np


SCHEMA = "drbx.fci_nodal.case.v1"


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _key(path):
    key = str(path).strip("/")
    if not key or any(part in ("", ".", "..") for part in key.split("/")):
        raise ValueError(f"Invalid case array path {path!r}")
    return key


class CaseWriter:
    """Publish on successful context exit. Writers serialize on the case directory."""

    def __init__(self, path, metadata=None, *, locked=False):
        self.path = Path(path)
        self.metadata = dict(metadata or {})
        self.entries = {}
        self.locked = locked

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = os.open(self.path.parent, os.O_RDONLY)
        try:
            if not self.locked:
                fcntl.flock(self.lock, fcntl.LOCK_EX)
            self.partial = self.path.with_name(f".{self.path.name}.pending")
            self.partial.unlink(missing_ok=True)
            self.file = Dataset(self.partial, "w", format="NETCDF4")
            self.file.set_fill_off()
        except BaseException:
            os.close(self.lock)
            raise
        return self

    def write(self, path, array):
        a = np.asarray(array)
        # Hash and convert strided views (for example wall columns or Fortran LU
        # matrices) in bounded C-order slices. Ordinary CSR arrays stay views.
        if a.nbytes <= 8 << 20 or a.ndim == 0:
            chunks = (a,)
        else:
            step = max(1, (8 << 20) // (a.nbytes // len(a)))
            chunks = (a[lo:lo + step] for lo in range(0, len(a), step))
        self.write_chunks(path, a.shape, a.dtype, chunks)

    def write_chunks(self, path, shape, dtype, chunks_iter):
        """Append consecutive first-axis slices, hashing their logical C-order bytes."""
        path = _key(path)
        if path in self.entries:
            raise ValueError(f"Duplicate case array {path}")
        shape = tuple(map(int, shape))
        dtype = np.dtype(dtype).newbyteorder("<")
        if dtype.kind not in "biuf" or any(n < 0 for n in shape):
            raise ValueError(f"Unsupported case array {path}: {shape}, {dtype}")
        group = self.file
        *parents, name = path.split("/")
        for parent in parents:
            group = group.groups[parent] if parent in group.groups else group.createGroup(parent)
        dims = []
        for axis, count in enumerate(shape):
            dim = f"{name}_dim{axis}"
            group.createDimension(dim, count)
            dims.append(dim)
        var = group.createVariable(name, "u1" if dtype.kind == "b" else dtype, tuple(dims),
                                   endian="little", fill_value=False)
        digest = hashlib.sha256()
        offset = 0
        for chunk in chunks_iter:
            a = np.asarray(chunk, dtype=dtype, order="C")
            if dtype.kind == "b":
                a = a.astype(np.uint8)
            if len(a.shape) != len(shape) or a.shape[1:] != shape[1:]:
                raise ValueError(f"Incorrect chunk shape for {path}: {a.shape}")
            count = a.shape[0] if shape else 1
            if offset + count > (shape[0] if shape else 1):
                raise ValueError(f"Too many values for {path}")
            if a.size:
                digest.update(memoryview(a).cast("B"))
                if shape:
                    var[offset:offset + count] = a
                else:
                    var.assignValue(a)
            offset += count
        if offset != (shape[0] if shape else 1):
            raise ValueError(f"Incomplete case array {path}")
        self.entries[path] = dict(shape=shape, dtype=dtype.str, sha256=digest.hexdigest())

    def alias(self, path, existing):
        path, existing = _key(path), _key(existing)
        if path in self.entries or existing not in self.entries:
            raise ValueError(f"Invalid case alias {path} -> {existing}")
        self.entries[path] = dict(alias=self.entries[existing].get("alias", existing))

    def __exit__(self, exc_type, exc, tb):
        try:
            try:
                if exc_type is None:
                    grid_keys = {"resolution", "eta_planes", "nfp", "symmetry", "nodes_per_plane",
                                 "owner_plane_offsets", "owners"}
                    shared_keys = {"tau", "mu", "reference_magnetic_field", "perpendicular_setup",
                                   "boundary_measure"}
                    sections = {"case": {}, "grid": {}, "shared": {}}
                    for key, value in self.metadata.items():
                        name = "grid" if key in grid_keys else "shared" if key in shared_keys else "case"
                        sections[name][key] = value
                    for name, values in sections.items():
                        group = self.file.groups.get(name)
                        if group is None:
                            group = self.file.createGroup(name)
                        group.setncattr("metadata", _json(values))
                    manifest = _json(dict(schema=SCHEMA, arrays=self.entries))
                    self.case_id = hashlib.sha256(_json([manifest, sections]).encode()).hexdigest()
                    self.file.setncattr("manifest", manifest)
                    self.file.setncattr("case_id", self.case_id)
            finally:
                self.file.close()
            if exc_type is None:
                os.replace(self.partial, self.path)
        finally:
            self.partial.unlink(missing_ok=True)
            os.close(self.lock)


class CaseReader:
    """Verify the manifest at open and array contents when requested."""

    def __init__(self, path):
        self.file = Dataset(path, "r")
        try:
            self.file.set_auto_maskandscale(False)
            manifest = self.file.getncattr("manifest")
            self.case_id = self.file.getncattr("case_id")
            sections = {name:json.loads(self.file.groups[name].getncattr("metadata"))
                        for name in ("case", "grid", "shared")}
            if hashlib.sha256(_json([manifest, sections]).encode()).hexdigest() != self.case_id:
                raise ValueError("Case manifest checksum mismatch")
            data = json.loads(manifest)
            if data["schema"] != SCHEMA:
                raise ValueError("Unsupported case schema")
            self.entries = data["arrays"]
            self.metadata = {k:v for values in sections.values() for k,v in values.items()}
        except BaseException:
            self.file.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def group(self, path):
        key = str(path).strip("/")
        prefix = key + "/" if key else ""
        children = {name[len(prefix):].split("/")[0] for name in self.entries if name.startswith(prefix)}
        if not key:
            children.update(self.file.groups)
        elif key in self.file.groups:
            children.update(self.file.groups[key].groups)
        return sorted(children)

    def _access(self, path):
        path = _key(path)
        path = self.entries[path].get("alias", path)
        entry = self.entries[path]
        var = self.file[path]
        dtype = np.dtype(entry["dtype"])
        stored = np.dtype("u1") if dtype.kind == "b" else dtype
        if tuple(entry["shape"]) != var.shape or np.dtype(var.dtype).newbyteorder("<") != stored:
            raise ValueError(f"Case array shape or dtype mismatch: {path}")
        return path, entry, var, dtype

    def read(self, path):
        path, entry, var, dtype = self._access(path)
        stored = np.dtype("u1") if dtype.kind == "b" else dtype
        a = np.asarray(var[...], order="C", dtype=stored)
        if hashlib.sha256(memoryview(a).cast("B") if a.size else b"").hexdigest() != entry["sha256"]:
            raise ValueError(f"Case array checksum mismatch: {path}")
        return a.astype(dtype, copy=False)

    def verify_all(self):
        def variables(group, prefix):
            for name in group.variables:
                yield prefix + name
            for name, child in group.groups.items():
                yield from variables(child, prefix + name + "/")

        stored = {key for key, entry in self.entries.items() if "alias" not in entry}
        if stored != set(variables(self.file, "")):
            raise ValueError("Case variables differ from the manifest")
        for path, entry in self.entries.items():
            if "alias" in entry:
                self._access(path)
                continue
            _, _, var, dtype = self._access(path)
            if dtype.kind == "b":
                dtype = np.dtype("u1")
            digest = hashlib.sha256()
            if var.ndim == 0:
                digest.update(np.asarray(var[...], dtype=dtype).tobytes())
            elif var.size:
                rows = max(1, (8 << 20) // (dtype.itemsize * int(np.prod(var.shape[1:]))))
                for first in range(0, var.shape[0], rows):
                    a = np.asarray(var[first:first + rows], dtype=dtype, order="C")
                    digest.update(memoryview(a).cast("B"))
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"Case array checksum mismatch: {path}")
        return self.case_id
