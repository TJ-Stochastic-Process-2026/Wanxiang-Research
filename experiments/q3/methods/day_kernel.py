"""Two jointly Gaussian daily paths with a random forecast offset."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

H = np.abs(np.subtract.outer(np.arange(96),np.arange(96)))
START = [.25,1.,.30,1.,.15,.94,.80,.90]
BOUNDS = [(.01,4),(.01,4),(.001,1.4),(.05,3),(.001,2),(.5,.995),(.3,.99),(.2,.99)]


def covariance(p):
    a,b,c,d,e,r,u,v=p
    shared=a+c*r**H
    return shared+d*u**H,shared,shared+b+e*v**H


def conditional(p,remove_offset=False):
    p=np.array(p,dtype=float)
    if remove_offset:p[1]=0.
    x,c,w=covariance(p)
    factor=cho_factor(w)
    mapping=cho_solve(factor,c.T)
    cov=x-c@mapping
    weights=cho_solve(factor,np.full(96,p[1]))
    offset_var=p[1]*(1-weights.sum())
    assert np.linalg.eigvalsh(cov).min()>0 and offset_var>=-1e-10
    return dict(mapping=mapping,scale=np.sqrt(cov.diagonal()),offset_weight=weights,
                offset_sd=np.sqrt(max(offset_var,0.)))


def observations(x,w):
    # Group days by their actual set of valid observed indices, including edges.
    mask,group=np.unique(np.isfinite(x),axis=0,return_inverse=True)
    records=[]
    for i,active in enumerate(mask):
        select=group==i
        idx=np.r_[np.flatnonzero(active),96:192]
        values=np.c_[x[select][:,active],w[select]]
        assert len(idx)>96 and np.isfinite(values).all()
        design=np.column_stack([idx<96,idx>=96]).astype(float)
        records.append((np.ix_(idx,idx),len(values),values.sum(0),values.T@values,design,np.eye(len(idx))))
    return records


def objective(p,blocks):
    # Exact Gaussian profile likelihood. Envelope theorem removes d(mean)/d(p).
    x,cross,w=covariance(p)
    full=np.block([[x,cross],[cross,w]])
    normal=np.zeros((2,2)); target=np.zeros(2)
    work=[];logdet=0.
    for key,n,total,gram,z,identity in blocks:
        L=cho_factor(full[key],lower=True,check_finite=False)
        Q=cho_solve(L,identity,check_finite=False)
        logdet+=2*n*np.log(L[0].diagonal()).sum()
        zq=z.T@Q
        normal+=n*zq@z
        target+=zq@total
        work.append(Q)
    mu=np.linalg.solve(normal,target)
    gradient=np.zeros_like(full)
    quadratic=0.
    for Q,(key,n,total,gram,z,_) in zip(work,blocks):
        center=z@mu
        mix=np.outer(center,total)
        scatter=gram-mix-mix.T+n*np.outer(center,center)
        L=Q@scatter
        quadratic+=np.trace(L)
        gradient[key]+=n*Q-L@Q
    a,b,c,d,e,r,u,v=p
    gx=gradient[:96,:96]
    gw=gradient[96:,96:]
    both=gx+gw+gradient[96:,:96]+gradient[:96,96:]
    grad=np.array([both.sum(),gw.sum(),(both*r**H).sum(),(gx*u**H).sum(),(gw*v**H).sum(),
                   (both*c*H*r**(H-1)).sum(),(gx*d*H*u**(H-1)).sum(),(gw*e*H*v**(H-1)).sum()])
    size=sum(t[1] for t in blocks)
    return .5*(logdet+quadratic)/size,.5*grad/size,mu


def fit(x,w):
    assert len(x)>1 and x.shape==w.shape
    blocks=observations(x,w)
    opt=minimize(lambda p:objective(p,blocks)[:2],START,method='L-BFGS-B',bounds=BOUNDS,
                 jac=True,options=dict(maxiter=400,ftol=1.e-12,maxls=80))
    if not opt.success:raise RuntimeError(opt.message)
    value,g,mu=objective(opt.x,blocks)
    return dict(params=opt.x,centers=mu,objective=value,gradient=g,days=len(x),points=int(np.isfinite(x).sum()),
                masks=len(blocks),iterations=opt.nit,message=str(opt.message),
                K=conditional(opt.x),NoD=conditional(opt.x,True))
