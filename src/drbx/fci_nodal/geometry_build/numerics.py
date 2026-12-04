import numpy as np
from .clipping import disk, tiles

def observe(ns,rays,k,angular_subdivisions,clip_bisections):
 N=ns['N'];hop=ns['HOP'];xy,_,tris=disk(N,angular_subdivisions*N);quads,owner,bb0,bb1=tiles(ns['build']()[1],N,angular_subdivisions)
 good,maps,arcs=rays.observe(xy,k,hop);edges=np.unique(np.sort(np.concatenate([tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]]),axis=1),axis=0);edges=edges[good[edges[:,0]]!=good[edges[:,1]]];inside=np.where(good[edges[:,0],None],xy[edges[:,0]],xy[edges[:,1]]);outside=np.where(good[edges[:,0],None],xy[edges[:,1]],xy[edges[:,0]]);ii=np.where(good[edges[:,0]],edges[:,0],edges[:,1]);im=maps[ii].copy();ia=arcs[ii].copy()
 for it in range(clip_bisections):
  mid=(inside+outside)/2;valid,mm,aa=rays.observe(mid,k,hop);inside[valid]=mid[valid];im[valid]=mm[valid];ia[valid]=aa[valid];outside[~valid]=mid[~valid]
 return dict(xy=xy,tris=tris,good=good,maps=maps,arcs=arcs,edges=edges,inside=inside,im=im,ia=ia,quad_vertices=np.concatenate(quads),quad_indptr=np.r_[0,np.cumsum([len(q) for q in quads])],owner=owner,bb0=bb0,bb1=bb1)

def face_quadrature(ns,ev,k,z):
 r=z['records'];q=np.c_[np.linalg.norm(r[:,2:4],axis=1),np.arctan2(r[:,3],r[:,2])%(2*np.pi),np.full(len(r),(k+1)*ns['HOP'])]
 if len(q):
  B,mag,A,pos=ev(q)
  mu=z['areas']*np.linalg.det(A)/q[:,0]*abs(B[:,2]/mag)
 else:mu=np.empty(0)
 return q,mu
