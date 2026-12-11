"""Common-admittance total-traction wall law, local rows only."""
import numpy as np
from scipy import linalg as la
p=np.array([2.,1.,1.,0.,0.]);a=np.array([2.,1.71,1.,0.,0.])
Ev=np.array([[0.,0.,0.,1.,0.],[0.,0.,0.,1.,-1.]])
Q=np.zeros((5,5));Q[0,4]=-1;Q[1,3]=2*.71/3;Q[1,4]=-2*1.71/3;Q[2,4]=-2/3;Q[3]=-p;Q[4]=-1836*a

def _admittance(s):
    ev,V=la.eig(s*Q);V=V.real;Li=la.inv(V);C0=Li[ev.real>1e-10]
    N=np.eye(5)[:3];K0=la.solve(np.vstack([C0,N]),np.vstack([np.zeros((2,5)),N]))
    F=s*np.stack([p,-a]);Y0=(Ev@K0)@F.T@la.inv(F@F.T)
    return Y0


def surface_admittance(sign):
    """Select the locked total-traction admittance by outward field direction."""
    import jax.numpy as jnp
    return jnp.where((sign > 0)[:, None, None], _admittance(1), _admittance(-1))
