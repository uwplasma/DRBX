"""Dense local tracing and midpoint samples for the cubic disk."""
import numpy as np

from .compiled_fieldline_tracer import trace


class Rays:
 def __init__(self,ev,steps):
  self.ev=ev;self.steps=steps
 def read(self,seeds,delta):
  seeds=np.array(seeds,float);seeds[:,1:]%=2*np.pi;delta=np.broadcast_to(delta,(len(seeds),)).copy()
  return dict(seed=seeds,delta=delta,**trace(self.ev,seeds,delta,self.steps))
 def sample(self,z,fraction):
  t=np.broadcast_to(fraction,(len(z['seed']),));i=np.minimum((t*self.steps).astype(int),self.steps-1);s=t*self.steps-i;c=z['history'][np.arange(len(t)),i];return np.einsum('ni,nij->nj',np.column_stack([np.ones(len(t)),s,s*s,s*s*s]),c)
 def observe(self,xy,k,hop):
  if not len(xy):
   return np.empty(0,bool),np.empty((0,2,2)),np.empty(0)
  pol=np.column_stack([np.minimum(np.linalg.norm(xy,axis=1),1-1e-10),np.arctan2(xy[:,1],xy[:,0])%(2*np.pi),np.full(len(xy),(k+1)*hop)]);pol[:,0]=np.maximum(pol[:,0],1e-10);zs=[self.read(pol,s*hop) for s in [-1,1]];times=[np.where(z['hit'],abs((z['wall'][:,2]-pol[:,2]+np.pi)%(2*np.pi)-np.pi)/hop,1.) for z in zs];good=(times[0]>=.5)&(times[1]>=.5);pos=[self.sample(z,.5) for z in zs];return good,np.stack([p[:,:2] for p in pos],1),pos[0][:,2]+pos[1][:,2]
