"""bounded indexed parallel assembly canonical source-window routing and disk CSR rows for application."""
from contextlib import closing
from heapq import merge
from itertools import islice
import sqlite3

import numpy as np
from scipy import sparse

from .job_storage import mapped, read


ROW_WINDOW=256
SOURCE_WINDOW=32000
MAX_NNZ=1_000_000


def append(path, data, dtype):
    with path.open('ab') as stream:
        np.asarray(data,dtype).tofile(stream)


def mapbin(path,dtype=np.int64):
    return np.memmap(path,dtype=dtype,mode='r') if path.stat().st_size else np.empty(0,dtype)


class Sink:
    """Append a bounded CSR window and expose disk-mapped owner rows."""
    def __init__(self,path,columns):
        self.path=path
        self.columns=columns
        path.mkdir()
        for name in ('data','indices','indptr'):
            (path/(name+'.bin')).touch()
        self.rows=self.nnz=0

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        if exc[0] is None:
            append(self.path/'indptr.bin',[self.nnz],np.int64)

    def append(self,A):
        A=A.tocsr()
        A.sum_duplicates();A.sort_indices()
        if A.nnz>MAX_NNZ:
            raise MemoryError('Application CSR window exceeds its entry bound')
        append(self.path/'data.bin',A.data,np.float64)
        append(self.path/'indices.bin',A.indices,np.int32)
        append(self.path/'indptr.bin',A.indptr[:-1]+self.nnz,np.int64)
        self.nnz+=A.nnz
        self.rows+=A.shape[0]


def rows(folder,begin,end,n):
    ptr=read(folder/'indptr.npy')[begin:end+1]
    lo,hi=int(ptr[0]),int(ptr[-1])
    if hi-lo>MAX_NNZ:
        raise MemoryError('Construction CSR row window exceeds application budget')
    data=read(folder/'data.npy')[lo:hi].copy()
    ids=read(folder/'indices.npy')[lo:hi].copy()
    return sparse.csr_matrix((data,ids,ptr-lo),shape=(end-begin,n))


def _route_face_pair_quadrature(paths, plane_paths, parts):
    """Merge per-plane IDs in the construction export's canonical order."""
    E = len(plane_paths)
    dtype = [('ids', np.int64), ('mu', np.float64), ('owner', np.int64)]

    def plane_stream(folder, owner):
        ids = read(folder/'moment_reduced_face_quadrature.npy')
        mu = read(folder/'mu.npy')
        if ids.ndim != 1 or ids.dtype != np.int64 or mu.shape != ids.shape or mu.dtype != np.float64:
            raise ValueError('Invalid owner moment-reduced face quadrature recipe leaves')
        for face, weight in zip(ids, mu, strict=True):
            yield int(face), float(weight), owner

    streams = [plane_stream(folder, plane*parts//E) for plane, folder in enumerate(plane_paths)]
    last = -1
    merged = merge(*streams, key=lambda row: row[0])
    ordinal = 0
    while batch := list(islice(merged, SOURCE_WINDOW)):
        data = np.asarray(batch, dtype=dtype)
        ids = data['ids']
        if ids[0] <= last or np.any(ids[1:] <= ids[:-1]):
            raise ValueError('Invalid canonical moment-reduced face quadrature recipe order')
        last = int(ids[-1])
        for owner in np.unique(data['owner']):
            take = np.flatnonzero(data['owner'] == owner)
            append(paths[owner]/'record_ordinals.bin', ordinal + take, np.int64)
            append(paths[owner]/'record_ids.bin', ids[take], np.int64)
            append(paths[owner]/'record_mu.bin', data['mu'][take], np.float64)
        ordinal += len(batch)
        if ordinal >= 2**31:
            raise ValueError('moment-reduced face quadrature recipe exceeds signed int32 capacity')


def build_parallel_routes(root,geometry,plane_paths,parts,P,n):
    """Source windows ordered as bounded indexed parallel assembly, with direct append to owner files."""
    E=len(plane_paths)
    names=['wall_ids','record_ordinals']
    names.extend(('record_ids', 'record_mu'))
    names.extend(key+'_'+suffix for key in ('C','K_N') for suffix in ('row','col','value'))
    paths=[]
    for owner in range(parts):
        folder=root/f'route_{owner:05d}'
        folder.mkdir()
        for key in names:
            (folder/(key+'.bin')).touch()
        paths.append(folder)

    def partition(nodes):
        return np.minimum((nodes//P)*parts//E,parts-1)

    for lo,hi in geometry.ranges('wall',SOURCE_WINDOW):
        nodes=geometry.read('wall',lo,hi)[:,0].astype(np.int64)
        owners=partition(nodes)
        for p in np.unique(owners):
            ids=lo+np.flatnonzero(owners==p)
            append(paths[p]/'wall_ids.bin',ids,np.int64)
    _route_face_pair_quadrature(paths, plane_paths, parts)
    for plane,folder in enumerate(plane_paths):
        H=read(folder/'wall_credited_parallel_mass.npy')
        for key,source in [('C','C'),('K_N','K')]:
            for lo in range(0,P,ROW_WINDOW):
                hi=min(lo+ROW_WINDOW,P)
                A=rows(folder/source,lo,hi,n)
                if key=='K_N':
                    A=(sparse.diags(1/H[lo:hi])@A).tocsr()
                co=A.tocoo()
                owners=partition(co.col)
                for p in np.unique(owners):
                    take=owners==p
                    append(paths[p]/(key+'_row.bin'),co.col[take],np.int64)
                    append(paths[p]/(key+'_col.bin'),plane*P+lo+co.row[take],np.int64)
                    append(paths[p]/(key+'_value.bin'),co.data[take],np.float64)
    return paths


class TransposeRows:
    """Disk offsets into route ordinals grouped by the export's plane row windows."""

    def __init__(self, folder, key, begin, end, plane_nodes):
        self.row = mapbin(folder/(key+'_row.bin'))
        self.col = mapbin(folder/(key+'_col.bin'))
        self.value = mapbin(folder/(key+'_value.bin'), np.float64)
        self.begin, self.end, self.plane_nodes = begin, end, plane_nodes
        self.windows_per_plane = (plane_nodes + ROW_WINDOW - 1)//ROW_WINDOW
        windows = ((end - begin)//plane_nodes)*self.windows_per_plane
        self.ends = np.memmap(folder/(key+'_window_ends.bin'), dtype=np.int64,
                              mode='w+', shape=(windows,))
        ordinal_path = folder/(key+'_ordinals.bin')
        self._index(ordinal_path)
        self.ordinals = ordinal_path.open('rb', buffering=0)

    def _windows(self, relative_rows):
        plane, row = np.divmod(relative_rows, self.plane_nodes)
        return plane*self.windows_per_plane + row//ROW_WINDOW

    def _index(self, path):
        for lo in range(0, len(self.row), SOURCE_WINDOW):
            relative = self.row[lo:lo+SOURCE_WINDOW] - self.begin
            if np.any((relative < 0) | (relative >= self.end - self.begin)):
                raise ValueError('Transpose route row outside its owner')
            windows, counts = np.unique(self._windows(relative), return_counts=True)
            self.ends[windows] += counts

        # Convert counts to exclusive starts in bounded batches. As ordinals
        # are written each start advances to the exclusive end of that window.
        previous = 0
        for lo in range(0, len(self.ends), SOURCE_WINDOW):
            offsets = self.ends[lo:lo+SOURCE_WINDOW]
            totals = previous + np.cumsum(offsets)
            offsets[0], offsets[1:] = previous, totals[:-1]
            previous = int(totals[-1])

        ordinal_bytes = np.dtype(np.int64).itemsize
        with path.open('wb') as stream:
            stream.truncate(len(self.row)*ordinal_bytes)
            for lo in range(0, len(self.row), SOURCE_WINDOW):
                windows = self._windows(self.row[lo:lo+SOURCE_WINDOW] - self.begin)
                order = np.argsort(windows, kind='stable')
                windows = windows[order]
                edges = np.r_[0, 1 + np.flatnonzero(windows[1:] != windows[:-1]), len(order)]
                ordinals = order.astype(np.int64, copy=False) + lo
                for start, stop in zip(edges[:-1], edges[1:]):
                    window = windows[start]
                    stream.seek(int(self.ends[window])*ordinal_bytes)
                    stream.write(ordinals[start:stop].tobytes())
                    self.ends[window] += stop - start

    def read(self, a, b, n):
        row = (a - self.begin) % self.plane_nodes
        if (not self.begin <= a < self.end or row % ROW_WINDOW
                or b != a + min(ROW_WINDOW, self.plane_nodes - row)):
            raise ValueError('Expected a plane row window of this transpose owner')
        window = self._windows(a - self.begin)
        start = int(self.ends[window-1]) if window else 0
        count = int(self.ends[window]) - start
        if count>MAX_NNZ:
            raise MemoryError('Application transpose window exceeds its entry bound')
        self.ordinals.seek(start*np.dtype(np.int64).itemsize)
        ordinal = np.fromfile(self.ordinals, dtype=np.int64, count=count)
        if len(ordinal) != count:
            raise ValueError('Truncated application transpose index')
        return sparse.csr_matrix((self.value[ordinal],(self.row[ordinal]-a,self.col[ordinal])),
                                 shape=(b-a,n))

    def close(self):
        self.ordinals.close()


def column_requests(folder,path,edges,owner):
    """Remote columns sorted by canonical ID, with a file-backed unique index."""
    requests={}
    if len(edges) == 2:
        return requests
    local_start, local_stop = edges[owner:owner+2]
    columns=mapbin(path/'indices.bin',np.int32)
    with closing(sqlite3.connect(folder/(path.name+'_columns.sqlite'))) as db:
        db.execute('pragma temp_store=FILE')
        db.execute('pragma cache_size=-8192')
        db.execute('create table ids(id integer primary key)')
        for lo in range(0,len(columns),SOURCE_WINDOW):
            batch = columns[lo:lo+SOURCE_WINDOW]
            remote = batch[(batch < local_start) | (batch >= local_stop)]
            db.executemany('insert or ignore into ids values (?)',
                           ((int(c),) for c in np.unique(remote)))
        for peer,(start,stop) in enumerate(zip(edges[:-1],edges[1:])):
            if peer==owner:
                continue
            query=' from ids where id>=? and id<?'
            bounds=(int(start),int(stop))
            size=db.execute('select count(*)'+query,bounds).fetchone()[0]
            if size:
                dest=mapped(folder/f'{path.name}_request_{peer}.npy',(size,),np.int32)
                cur=db.execute('select id'+query+' order by id',bounds)
                for lo in range(0,size,SOURCE_WINDOW):
                    batch=np.asarray(cur.fetchmany(SOURCE_WINDOW),np.int32).ravel()
                    dest[lo:lo+len(batch)]=batch
                requests[str(peer)]=size
    return requests
