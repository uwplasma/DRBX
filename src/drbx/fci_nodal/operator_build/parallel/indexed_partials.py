import numpy as np
from scipy import sparse

class Indexed:
 def __init__(self,rows,cols,value):self.rows=np.asarray(rows,np.int64);self.cols=None if cols is None else np.asarray(cols,np.int64);self.value=value
 @property
 def nbytes(self):
  if self.cols is None:
   return self.rows.nbytes + self.value.nbytes
  matrix = self.value
  return (self.rows.nbytes + self.cols.nbytes + matrix.data.nbytes
          + matrix.indices.nbytes + matrix.indptr.nbytes)
 def __add__(self,other):
  if other is None:return self
  rows=np.union1d(self.rows,other.rows)
  if self.cols is None:
   shape=(len(rows),)+self.value.shape[1:];a=np.zeros(shape,dtype=self.value.dtype);b=np.zeros(shape,dtype=other.value.dtype)
   a[np.searchsorted(rows,self.rows)]=self.value;b[np.searchsorted(rows,other.rows)]=other.value
   return Indexed(rows,None,a+b)
  cols=np.union1d(self.cols,other.cols)
  def remap(x):
   a=x.value.tocoo();return sparse.csr_matrix((a.data,(np.searchsorted(rows,x.rows)[a.row],np.searchsorted(cols,x.cols)[a.col])),shape=(len(rows),len(cols)))
  return Indexed(rows,cols,remap(self)+remap(other))
 def subset(self,lo,hi):
  ix=np.flatnonzero((self.rows>=lo)&(self.rows<hi));v=self.value[ix]
  if self.cols is None:return Indexed(self.rows[ix],None,v)
  used=np.unique(v.indices);return Indexed(self.rows[ix],self.cols[used],v[:,used].tocsr())

class Tree:
    """Balanced sums in arrival order, with the size of retained partial results."""

    def __init__(self):
        self.levels = []
        self.nbytes = 0

    def push(self, value):
        level = 0
        while self.levels and self.levels[-1][0] == level:
            _, left = self.levels.pop()
            if left is not None:
                self.nbytes -= left.nbytes
                value = left if value is None else left + value
            level += 1
        self.levels.append((level, value))
        if value is not None:
            self.nbytes += value.nbytes

    def total(self):
        result = None
        for _, left in reversed(self.levels):
            if left is not None:
                result = left if result is None else left + result
        return result
