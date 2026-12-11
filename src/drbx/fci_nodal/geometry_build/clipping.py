"""Immutable dual-cell tiles for the indexed bulk polygon intersections."""
import numpy as np

def tiles(cells,N,angular_subdivisions):
 tau=2*np.pi
 angles=np.unique(np.round(np.r_[np.arange(angular_subdivisions*N)*tau/(angular_subdivisions*N),cells[:,2:4].ravel()%tau],13))
 out=[];owners=[]
 for j,(r0,r1,t0,t1) in enumerate(cells):
  local=np.r_[angles-tau,angles,angles+tau];ts=np.r_[t0,local[(local>t0+1e-12)&(local<t1-1e-12)],t1];ts.sort()
  for a,b in zip(ts[:-1],ts[1:]):
   q=np.array([[r0*np.cos(a),r0*np.sin(a)],[r1*np.cos(a),r1*np.sin(a)],[r1*np.cos(b),r1*np.sin(b)],[r0*np.cos(b),r0*np.sin(b)]])
   if r0==0:q=q[:3]
   out.append(q);owners.append(j)
 return out,np.array(owners),np.array([q.min(0) for q in out]),np.array([q.max(0) for q in out])
