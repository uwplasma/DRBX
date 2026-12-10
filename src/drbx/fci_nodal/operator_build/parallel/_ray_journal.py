"""Immutable fitted evaluator followed by append-only committed ray calls."""
from collections import deque
import hashlib
import json
import os
import zlib


JOURNAL_VERSION = 3


def _record(value):
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("ascii")
    return b"%08x " % zlib.crc32(data) + data + b"\n"


def _decode(line, ordinal):
    checksum, _, data = line[:-1].partition(b" ")
    if checksum != b"%08x" % zlib.crc32(data):
        raise ValueError(f"Ray checkpoint checksum mismatch at record {ordinal}")
    return json.loads(data)


def _header(stream):
    line = stream.readline(1 << 20)
    if not line.endswith(b"\n"):
        raise ValueError("Missing or incomplete ray checkpoint header")
    header = _decode(line, 0)
    if header.get("version") != JOURNAL_VERSION:
        raise ValueError("Unsupported ray checkpoint version. Start a fresh trace in a new case directory.")
    size = header["fit"]["bytes"]
    if type(size) is not int or size < 0 or size > os.fstat(stream.fileno()).st_size - stream.tell():
        raise ValueError("Incomplete ray checkpoint fitted evaluator")
    return header


class RayJournal:
    @staticmethod
    def read_fit(root, input_identity, expected_digest=None, *, reserve=None):
        """Read and authenticate the original fit before restoring any numerical data."""
        path = root / "calls.journal"
        if not path.exists():
            return None
        with path.open("rb") as stream:
            header = _header(stream)
            if header["ray"]["identity"]["input"] != input_identity:
                raise ValueError("Ray checkpoint inputs differ from the requested build")
            fit = header["fit"]
            if not fit["bytes"]:
                raise ValueError("Ray checkpoint contains no fitted evaluator")
            if expected_digest is not None and fit["sha256"] != expected_digest:
                raise ValueError("Ray checkpoint fitted evaluator differs from the published case")
            if reserve is not None:
                reserve(fit["bytes"])
            payload = stream.read(fit["bytes"])
            if hashlib.sha256(payload).hexdigest() != fit["sha256"]:
                raise ValueError("Ray checkpoint fitted evaluator checksum mismatch")
            return payload

    def __init__(self, root, header, replay_only, check_memory, make_fit=None):
        self.path = root / "calls.journal"
        self.end = 0
        self.calls = deque()
        if self.path.is_file():
            with self.path.open("rb") as stream:
                desc = _header(stream)
                if desc["ray"] != header:
                    raise ValueError("Ray checkpoint inputs differ from the requested build")
                self.fit_digest = desc["fit"]["sha256"]
                stream.seek(desc["fit"]["bytes"], os.SEEK_CUR)
                self.end = stream.tell()
                if check_memory is not None:
                    check_memory(4 * (os.fstat(stream.fileno()).st_size - self.end), "checkpoint index")
                for ordinal, line in enumerate(stream, start=1):
                    if not line.endswith(b"\n"):
                        break   # An interrupted append is outside the committed prefix.
                    index, call = _decode(line, ordinal)
                    if index != ordinal - 1:
                        raise ValueError("Ray checkpoint calls are out of order")
                    self.calls.append(call)
                    self.end = stream.tell()
        elif replay_only:
            raise FileNotFoundError(f"Polygon replay requires the completed ray ledger at {self.path}")
        else:
            pending = root / "calls.journal.tmp"
            root.mkdir(parents=True, exist_ok=True)
            if any(p != pending for p in root.iterdir()):
                raise ValueError("Ray checkpoint directory contains files without a journal")
            payload = make_fit() if make_fit is not None else b""
            self.fit_digest = hashlib.sha256(payload).hexdigest()
            descriptor = dict(bytes=len(payload), sha256=self.fit_digest)
            with pending.open("wb") as stream:
                stream.write(_record(dict(version=JOURNAL_VERSION, ray=header, fit=descriptor)))
                stream.write(payload)
                self.end = stream.tell()
            pending.replace(self.path)

    @staticmethod
    def fit_digest_at(root):
        """Return the checksum binding an exported case to its tracing checkpoint."""
        with (root / "calls.journal").open("rb") as stream:
            return _header(stream)["fit"]["sha256"]

    def append(self, ordinal, call):
        record = _record((ordinal, call))
        with self.path.open("r+b") as stream:
            stream.seek(self.end)
            stream.truncate()
            stream.write(record)
        self.end += len(record)
