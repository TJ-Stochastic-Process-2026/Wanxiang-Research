"""Train only, from residual/combo/solution.py and mechanism/power.py."""
import numpy as np
from scipy.optimize import least_squares
def _power(train):
    g=train.lmd_ghi.to_numpy().reshape(-1,96)/1000
    t=train.lmd_temp.to_numpy().reshape(-1,96)-25
    p=(train.power_mw/train.capacity_mw).to_numpy().reshape(-1,96)
    ok=(g>.005)&(p>0)
    e=p/np.where(ok,g,np.nan)
    def corrected(par):
        return e/(1-par[0]*t-par[1]*g)
    def fun(par):
        a=np.log(corrected(par))
        return (a-np.nanmean(a,1,keepdims=True))[ok]
    opt=least_squares(fun,[.002,.08],bounds=([0.,0.],[.01,.3]))
    if not opt.success:raise RuntimeError(opt.message)
    b=opt.x
    ratio=np.nanmean(corrected(b),axis=1)
    ids=train.site.iloc[::96].to_numpy()
    return b,{s:ratio[ids==s].mean() for s in np.unique(ids)}

def power_fit(train):
    beta,eta=_power(train)
    g=train.lmd_ghi.to_numpy().reshape(-1,96)/1000
    t=train.lmd_temp.to_numpy().reshape(-1,96)-25
    p=(train.power_mw/train.capacity_mw).to_numpy().reshape(-1,96)
    eff=np.array([eta[s] for s in train.site.iloc[::96]])[:,None]
    valid=(g>.005)&(p>0)
    ratio=p/np.where(valid,g*eff*(1-beta[0]*t-beta[1]*g),np.nan)
    day=np.nanmean(ratio,axis=1)
    count=valid.sum(1)
    v=ratio/day[:,None]
    var=np.nanvar(v,axis=1,ddof=1)
    point_var=np.average(var,weights=count-1)
    day_var=max(0.,day.var(ddof=1)-np.mean(point_var/count))
    return beta,eta,float(np.sqrt(day_var)),float(np.sqrt(point_var))
