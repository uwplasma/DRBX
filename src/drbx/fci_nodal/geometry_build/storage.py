"""Append independently checksummed dense-ray batches to a plane checkpoint."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .parallel_geometry_reader import DONE, HEADER, MAGIC


class FrameWriter:
    def __init__(self, root, filename):
        self.root = Path(root)
        self.path = self.root / filename

    def write(self, relative, values, *, stream):
        identity = hashlib.sha256(json.dumps(relative, separators=(',', ':')).encode()).hexdigest()
        entries = {}
        payload = bytearray()
        for name, value in values.items():
            value = np.asarray(value)
            if value.dtype.hasobject:
                raise TypeError('Object arrays are unsupported')
            raw = value.tobytes(order='C')
            payload.extend(bytes((-len(payload)) % 64))
            entries[name] = dict(path='data.bin', offset=len(payload), shape=list(value.shape),
                                 dtype=value.dtype.str, bytes=len(raw))
            payload.extend(raw)
        digest = hashlib.sha256(payload).hexdigest()
        for entry in entries.values():
            entry['sha256'] = digest
        record = dict(identity=identity, meta={}, arrays=entries,
                      data_files={'data.bin': dict(bytes=len(payload), sha256=digest)},
                      storage='geometry-indexed-stage-v1')
        body = json.dumps(dict(logical=relative, record=record),
                          separators=(',', ':')).encode()
        start = stream.tell()
        header = HEADER.pack(MAGIC, len(body), len(payload))
        padding = bytes((-(start + len(header) + len(body))) % 64)
        data = start + len(header) + len(body) + len(padding)
        checksum = hashlib.sha256(header + body + padding)
        checksum.update(payload)
        stream.write(header + body + padding)
        stream.write(payload)
        stream.write(checksum.digest() + DONE)
        frame = dict(path=self.path.name, offset=start, bytes=data + len(payload) + 40 - start,
                     sha256=checksum.hexdigest())
        record['frame'] = frame
        return record
