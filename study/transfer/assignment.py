"""How far can two equally balanced pairing policies differ?

Doubly stochastic joint tables scaled by 1/m. Population constraints are
exact only when metrics supplied are exact. Computations are floating point.
"""
import numpy as np
from scipy.optimize import linprog

def contrast(target,*metrics):
    """Maximize mean difference in 'target' at equal mean of each metric.
    Return high and low joint probability matrices, and dual coefficients.
    Every marginal is uniform. No assumption of causal identification.
    """
    t=np.asarray(target,float)
    m=len(t)
    if t.shape!=(m,m) or m<2 or not np.isfinite(t).all():
        raise ValueError('finite square target required')
    T=t.ravel()
    A=np.zeros((2*m-1,m*m))
    for i in range(m):
        A[i,i*m:(i+1)*m]=1
        if i<m-1:
            A[m+i,i::m]=1
    z=np.zeros_like(A)
    B=np.block([[A,z],[z,A]])
    rhs=np.full(len(B),1/m)
    for g in metrics:
        g=np.asarray(g,float)
        if g.shape!=t.shape or not np.isfinite(g).all():
            raise ValueError('metric must be finite, same shape as target')
        B=np.vstack([B,np.r_[g.ravel(),-g.ravel()]])
        rhs=np.r_[rhs,0]
    scale=max(abs(T).max(),1e-10)
    cost=np.r_[-T,T]/scale
    sol=linprog(cost,A_eq=B,b_eq=rhs,method='highs-ds',
                options={'primal_feasibility_tolerance':1e-9,
                         'dual_feasibility_tolerance':1e-9})
    if not sol.success:
        raise ArithmeticError(sol.message)
    high,low=sol.x.reshape(2,m,m)
    dual=sol.eqlin.marginals
    if (abs(B@sol.x-rhs).max()>1e-7 or (dual@B-cost).max()>1e-7
            or abs(dual@rhs-sol.fun)>1e-7 or sol.x.min() < -1e-7):
        raise ArithmeticError('LP certificate failed')
    return high,low,-scale*dual[2*len(A):]

def design(*metrics):
    """Maximal separation in reuse at equality of specified mean metrics."""
    return contrast(np.eye(len(metrics[0])),*metrics)[:2]

def width(target,*metrics):
    a,b,_=contrast(target,*metrics)
    return float(np.sum((a-b)*target))
