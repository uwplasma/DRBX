from collections import OrderedDict
from pathlib import Path
import base64,hashlib,json,struct
import numpy as np

PARALLEL_GEOMETRY_READER_SCHEMA = 'drbx.parallel.geometry_reader.v3'
LEGACY_READER_SCHEMA = 'drbx.parallel.geometry_reader.v2'

FRAME_PREFIX = 'geometry_frame:'
FRAME_READER_SENTINEL = '_indexed_frame_reader_installed'

MAGIC=b'GUNIT13\0'
DONE=b'GCOMMIT1'
HEADER=struct.Struct('<8sQQ')
MAX_OPEN_CONTAINERS = 128

def encode(frame,root):
    return encode_frame(dict(frame, path=str((Path(root)/frame['path']).resolve())))


def encode_frame(frame):
    return FRAME_PREFIX + base64.urlsafe_b64encode(json.dumps(frame, separators=(',', ':')).encode()).decode()

def runs(ids):
 if not len(ids):return
 start=0
 for i in range(1,len(ids)):
  if int(ids[i])!=int(ids[i-1])+1:yield start,i;start=i
 yield start,len(ids)

def _reference(ref):
    return json.loads(base64.urlsafe_b64decode(ref[len(FRAME_PREFIX):]))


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


def frame_info(ref, verify=False):
    frame = _reference(ref)
    with Path(frame['path']).open('rb') as stream:
        meta, data = _frame_info(stream, frame, verify)
    return frame, meta, data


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


def get(ref, keys=None, verify=False):
    frame = _reference(ref)
    with Path(frame['path']).open('rb') as stream:
        return _get(stream, frame, keys, verify)


class FrameReader:
    """Reuse read-only handles to immutable containers across frame selections."""

    def __init__(self):
        self.containers = OrderedDict()

    def get(self, ref, keys, verify):
        return self.get_frame(_reference(ref), keys, verify)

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

def install_parallel_geometry_reader(indexed_stage):
 """Q adopts one I/O dispatch; its IndexedGeometryArray/View and all kernels are unchanged."""
 if getattr(indexed_stage,FRAME_READER_SENTINEL,False):return
 old_get=indexed_stage.get;old_info=indexed_stage.info
 indexed_stage.get=lambda ref,keys=None,verify=False:get(ref,keys,verify) if ref.startswith(FRAME_PREFIX) else old_get(ref,keys,verify)
 indexed_stage.info=lambda ref,verify=False:frame_info(ref,verify) if ref.startswith(FRAME_PREFIX) else old_info(ref,verify)
 setattr(indexed_stage,FRAME_READER_SENTINEL,True)
