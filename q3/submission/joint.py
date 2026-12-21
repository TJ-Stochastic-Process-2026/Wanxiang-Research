"""Covariance ML and conditional kernel from joint/shared.py, without the global label probe."""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor,cho_solve
def stats(x,y):
    # Observed and forecast logit averages are separate fixed effects.
    # Include the complete forecast day and a common 8.25-hour measured window.
    a=np.c_[x[:,33:66],y]
    assert np.isfinite(a).all()
    return a
def covariance(p):
    a,b,c,d,e,r,u,v=p
    h=np.abs(np.subtract.outer(np.r_[33:66,0:96],np.r_[33:66,0:96]))
    one=np.ones_like(h,dtype=float)
    fast=one.copy();fast[33:,:]=0;fast[:,33:]=0
    noisy=one.copy();noisy[:33,:]=0;noisy[:,:33]=0
    partial=np.array([one,noisy,r**h,fast*u**h,noisy*v**h,c*h*r**(h-1),d*h*u**(h-1)*fast,e*h*v**(h-1)*noisy])
    return np.einsum('i,ijk->jk',p[:5],partial[:5]),partial
def fit_joint(x,y,common=True):
    a=stats(x,y)
    mu=np.repeat([np.nanmean(x),y.mean()],[33,96])
    S=(a-mu).T@(a-mu)/len(a)
    def obj(p):
        mat,grad=covariance(p)
        L=cho_factor(mat)
        inv=cho_solve(L,np.eye(len(mat)))
        T=inv@S
        return np.trace(T)+2*np.log(np.diag(L[0])).sum(),np.einsum('ij,kij->k',inv-T@inv,grad)
    bds=[(.01,4),(.01,4),(.001,1.4) if common else (0,0),(.05,3),(.001,2),(.5,.995),(.3,.99),(.2,.99)]
    ans=minimize(obj,[.29,1.45,.35,1.2,.1,.95,.81,.92],jac=True,bounds=bds,method='L-BFGS-B',options={'ftol':1e-12,'maxls':80,'maxiter':2000})
    if not ans.success: raise RuntimeError(ans.message)
    return ans.x,mu
def nll(x,y,p,mu):
    a=stats(x,y)-mu
    L=cho_factor(covariance(p)[0])
    return np.sum(a*cho_solve(L,a.T).T,1)*.5+np.log(np.diag(L[0])).sum()
def kernel(p):
    a,b,c,d,e,r,u,v=p
    h=np.abs(np.subtract.outer(np.arange(96),np.arange(96)))
    shared=a+c*r**h
    return np.linalg.solve(shared+b+e*v**h,shared)
