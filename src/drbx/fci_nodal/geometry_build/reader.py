from pathlib import Path
from collections import OrderedDict
import numpy as np
from .parallel_geometry_reader import FrameReader
from .storage import load, verify, arrays, connect_ro
from .._hashing import sha256_file as sha

GEOMETRY_SCHEMA = 'drbx.geometry.partitioned.v4'
FRAME_SCHEMAS = ('drbx.geometry.partitioned.v3', GEOMETRY_SCHEMA)
GEOMETRY_SCHEMAS = ('drbx.geometry.partitioned.v2', *FRAME_SCHEMAS)


def _digest(path, file_hashes):
 return sha(path) if file_hashes is None else file_hashes.get(str(path))


class GeometryReader:
 def __init__(self,root,verify_index=True,*,file_hashes=None):
  self.root=Path(root).resolve();self.manifest=load(self.root/'geometry.json');p=self.root/'index.sqlite'
  schema=self.manifest['schema']
  if schema not in GEOMETRY_SCHEMAS:raise ValueError(f'Unsupported indexed geometry schema: {schema}')
  if verify_index and _digest(p,file_hashes)!=self.manifest['index_sha256']:raise RuntimeError('Geometry index changed')
  self.db=connect_ro(p)
  self.frames=FrameReader() if schema in FRAME_SCHEMAS else None
  self.has_leaf_hashes=bool(self.db.execute('select 1 from sqlite_master where name="leaf_hashes"').fetchone());self.validated=OrderedDict()

 def _container(self,relative):
  path=Path(relative)
  if path.is_absolute() or '..' in path.parts:raise RuntimeError(f'Invalid geometry container path: {relative}')
  return self.root/path

 def _frame(self,path):
  row=self.db.execute('select container,offset,bytes,sha256 from builder_frames where path=?',(path,)).fetchone()
  if row is None:raise RuntimeError(f'Missing builder frame: {path}')
  container,offset,size,digest=row
  return dict(path=str(self._container(container)),offset=offset,bytes=size,sha256=digest)

 def verify_containers(self,file_hashes=None):
  """Check the compact builder links and the complete files they bind."""
  if self.frames is None:return
  missing=self.db.execute('''select path from chunks where not exists
                             (select 1 from builder_frames where path=chunks.path) limit 1''').fetchone()
  if missing is not None:raise RuntimeError(f'Missing builder frame: {missing[0]}')
  missing=self.db.execute('''select container from builder_frames where not exists
                             (select 1 from builder_containers where path=builder_frames.container) limit 1''').fetchone()
  if missing is not None:raise RuntimeError(f'Missing builder container digest: {missing[0]}')
  for relative,digest in self.db.execute('select path,sha256 from builder_containers order by path'):
   path=self._container(relative)
   if _digest(path,file_hashes)!=digest:raise RuntimeError(f'Builder container changed: {path}')

 def _remember_leaf(self,path):
  self.validated[path]=True
  self.validated.move_to_end(path)
  if len(self.validated)>128:self.validated.popitem(last=False)

 def verify_leaf(self,path):
  if path in self.validated:self.validated.move_to_end(path);return
  if self.frames is not None:
   self.frames.get_frame(self._frame(path),[],verify=True)
  elif self.has_leaf_hashes:
   row=self.db.execute('select sha256 from leaf_hashes where path=?',(path,)).fetchone()
   if not row or sha(self.root/path/'complete.json')!=row[0]:raise RuntimeError('Leaf manifest changed')
   verify(self.root/path)
  self._remember_leaf(path)

 def _read_leaf(self,path,keys):
  if self.frames is None:
   self.verify_leaf(path)
   return arrays(self.root/path,keys)
  values=self.frames.get_frame(self._frame(path),keys,verify=path not in self.validated)
  self._remember_leaf(path)
  return values

 def close(self):
  self.db.close()
  if self.frames is not None:self.frames.close()
 def shape(self,name):return tuple(self.manifest['arrays'][name]['shape'])
 def read(self,name,lo,hi):
  spec=self.manifest['arrays'][name];n=spec['shape'][0]
  if not 0<=lo<=hi<=n:raise IndexError((name,lo,hi,n))
  if hi-lo>32000:raise MemoryError('Use bounded logical ranges of at most32000 rows')
  out=np.empty((hi-lo,*spec['shape'][1:]),np.dtype(spec['dtype']));coverage=np.zeros(hi-lo,np.uint8)
  for path,key,idskey,a,b in self.db.execute('select path,key,ids_key,lo,hi from chunks where name=? and lo<? and hi>? order by sequence',(name,hi,lo)):
   z=self._read_leaf(path,[key,idskey]);ids=z[idskey];i=np.searchsorted(ids,lo);j=np.searchsorted(ids,hi);which=ids[i:j]-lo
   if np.any(coverage[which]):raise RuntimeError('Duplicate logical records')
   out[which]=z[key][i:j];coverage[which]=1
  if not np.all(coverage):raise RuntimeError(('Missing immutable range',name,lo,hi,np.flatnonzero(~coverage.astype(bool))[:10].tolist()))
  return out
 def ranges(self,name='faces',outer=32000,inner=8192):
  """Original source shards reset inner8192; geometry files do not."""
  n=self.shape(name)[0]
  for lo in range(0,n,outer):
   hi=min(lo+outer,n)
   for a in range(lo,hi,inner):yield (lo,hi,a,min(a+inner,hi))
 def route(self,physical_plane,owners):return min(physical_plane*owners//self.manifest['E'],owners-1)


 @property
 def faces(self):return RangeArray(self,'faces')

class RangeArray:
 """Bounded c['face'][lo:hi] interface with an explicit bounded slice cap."""
 def __init__(self,reader,name):self.reader=reader;self.name=name;self.shape=reader.shape(name);self.dtype=np.dtype(reader.manifest['arrays'][name]['dtype'])
 def __len__(self):return self.shape[0]
 def __getitem__(self,item):
  if not isinstance(item,slice) or item.step not in [None,1]:raise TypeError('Use explicit canonical slice; arbitrary gathers belong to a destination index')
  lo,hi,_=item.indices(len(self))
  if hi-lo>32000:raise MemoryError('Global geometry gather refused; use bounded indexed ranges')
  return self.reader.read(self.name,lo,hi)
 def __array__(self,*args,**kw):raise MemoryError('Global geometry materialization is not supported')
