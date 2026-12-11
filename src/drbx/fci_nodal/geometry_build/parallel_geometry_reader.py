"""Read checksummed ray batches from the plane tracing checkpoints."""
from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import struct
import numpy as np

MAGIC=b'GUNIT13\0'
DONE=b'GCOMMIT1'
HEADER=struct.Struct('<8sQQ')
MAX_OPEN_CONTAINERS = 128

def _frame_info(stream, ref, verify):
    stream.seek(ref['offset'])
    head = stream.read(HEADER.size)
    if len(head) != HEADER.size:
        raise RuntimeError('Torn geometry frame')
    magic, nmeta, size = HEADER.unpack(head)
    if magic != MAGIC or nmeta > 16*1024**2:
        raise RuntimeError('Geometry frame header differs')
    record = json.loads(stream.read(nmeta))['record']
    data = ((ref['offset'] + HEADER.size + nmeta + 63)//64)*64
    stream.seek(data + size)
    tail = stream.read(40)
    if (len(tail) != 40 or tail[32:] != DONE or tail[:32].hex() != ref['sha256']
            or data + size + 40 - ref['offset'] != ref['bytes']):
        raise RuntimeError('Geometry frame is not committed')
    if verify:
        stream.seek(ref['offset'])
        digest = hashlib.sha256()
        left = ref['bytes'] - 40
        while left:
            batch = stream.read(min(left, 1024**2))
            if not batch:
                raise RuntimeError('Frame truncated')
            digest.update(batch)
            left -= len(batch)
        if digest.hexdigest() != ref['sha256']:
            raise RuntimeError('Geometry frame checksum differs')
    return dict(key=record['identity'], arrays=record['arrays']), data


def _get(stream, frame, keys, verify, buffered=False):
    meta, data = _frame_info(stream, frame, verify)
    out = {}
    payload = None
    if buffered and keys is None:
        size = max((s['offset'] + s['bytes'] for s in meta['arrays'].values()), default=0)
        stream.seek(data)
        payload = bytearray(size)
        if stream.readinto(payload) != size:
            raise RuntimeError('Frame truncated')
    for key, spec in meta['arrays'].items():
        if keys is not None and key not in keys:
            continue
        dtype, shape = np.dtype(spec['dtype']), tuple(spec['shape'])
        if buffered:
            if payload is None:
                stream.seek(data + spec['offset'])
                raw = bytearray(spec['bytes'])
                if stream.readinto(raw) != len(raw):
                    raise RuntimeError('Frame truncated')
                out[key] = np.frombuffer(raw, dtype).reshape(shape)
            else:
                out[key] = np.ndarray(shape, dtype, buffer=payload, offset=spec['offset'])
            continue
        out[key] = (np.memmap(stream, dtype=dtype, mode='r', offset=data+spec['offset'], shape=shape)
                    if spec['bytes'] else np.empty(shape, dtype))
    return out


class FrameReader:
    """Reuse read-only handles to immutable containers across frame selections."""

    def __init__(self):
        self.containers = OrderedDict()

    def get_frame(self, frame, keys, verify, *, buffered=False):
        path = frame['path']
        stream = self.containers.get(path)
        if stream is None:
            if len(self.containers) == MAX_OPEN_CONTAINERS:
                _, prior = self.containers.popitem(last=False)
                prior.close()
            stream = self.containers[path] = Path(path).open('rb')
        self.containers.move_to_end(path)
        return _get(stream, frame, keys, verify, buffered)

    def close(self):
        for stream in self.containers.values():
            stream.close()
        self.containers.clear()
