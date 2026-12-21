"""Two-source fit. No data from the third station are used by these estimators."""
import numpy as np
from scipy.optimize import least_squares
from sklearn.mixture import GaussianMixture
from estimate import (SITES, matrix, proxy_raw, observed_bounds, decompose, observed,
                      fit_temperature, forecast, gls_x, power_fit, fit_joint, classify)
from sun import DAYS,HOUR,fit_limits
from causal import latent_day,residual_fit
def basis(p, days=DAYS):
    mu = np.array(p[:2])[:,None,None]
    length = p[2] + p[3]*np.cos(2*np.pi*(days-p[4])/365)
    phase = np.pi*(HOUR - mu)/length[None,:,None]
    b = np.maximum(np.cos(phase),0)
    b[b < 1e-10] = 0  # 恰落在日界的离散时刻
    harmonic = p[6]*np.cos(2*np.pi*(HOUR-p[7])/24)
    return b**p[5], harmonic


def profile(ghi,temp,p,days=DAYS,use=None):
    """逐站日拟合 G = B * (offset + slope * (T - 日温谐波))，两端不直接除以 B。"""
    b, harmonic = basis(p,days)
    x = temp-harmonic
    w = b*b
    if use is not None:
        w *= use
    xmean = (w*x).sum(-1,keepdims=True)/w.sum(-1,keepdims=True)
    xc = x-xmean
    gb = ghi*b if use is None else ghi*b*use
    slope = (gb*xc).sum(-1,keepdims=True)/(w*xc**2).sum(-1,keepdims=True)
    offset = gb.sum(-1,keepdims=True)/w.sum(-1,keepdims=True) - slope*xmean
    y = offset/slope + x
    estimated = b*slope*y
    return estimated, slope[...,0], y


def identify(ghi,temp,cutoff):
    days = DAYS[:cutoff]
    g,t=ghi[:,:cutoff],temp[:,:cutoff]
    daylight = g>0
    first = daylight.argmax(-1)
    last = 95-daylight[...,::-1].argmax(-1)
    mu0 = (first+last).mean(-1)/8
    design = np.column_stack([np.ones(cutoff),np.cos(2*np.pi*days/365),np.sin(2*np.pi*days/365)])
    level,cosine,sine=np.linalg.lstsq(design,(last-first+1).mean(0)/4,rcond=None)[0]
    peak = np.arctan2(sine,cosine)*365/(2*np.pi)%365
    temp0 = t.mean((0,1))
    design_t=np.column_stack([np.ones(96),np.cos(2*np.pi*HOUR/24),np.sin(2*np.pi*HOUR/24)])
    _,tc,ts = np.linalg.lstsq(design_t,temp0,rcond=None)[0]
    initial = np.r_[mu0,level,np.hypot(cosine,sine),peak,1.,np.hypot(tc,ts),np.arctan2(ts,tc)*24/(2*np.pi)%24]
    def errors(p):
        return (profile(g,t,p,days)[0]-g).ravel()
    # A short prefix can yield an out-of-bounds harmonic initialization.
    initial=np.clip(initial,[10,10,10,0,120,.5,3,12],[14,14,14,4,220,2.,7,16])
    res = least_squares(errors,initial,xtol=1e-11,ftol=1e-11,x_scale='jac',
                        bounds=([10,10,10,0,120,.5,3,12],[14,14,14,4,220,2.,7,16]))
    if not res.success:
        raise RuntimeError(res.message)
    return initial,res.x


def fit_core(train, with_joint=False):
    ids=sorted(train.site.unique())
    assert len(ids)==2
    n = len(train)//(2*96)
    assert train.site.iloc[::96].tolist()==[s for s in ids for _ in range(n)]
    assert np.array_equal(train.time.iloc[::96].dt.dayofyear,np.tile(np.arange(1,n+1),2))
    assert all((g.time.diff().iloc[1:]==np.timedelta64(15,'m')).all() for _,g in train.groupby('site'))
    g,t=(matrix(train,k).reshape(2,n,96) for k in ['nwp_ghi','nwp_temp'])
    _,p=identify(g,t,n)
    noons=dict(zip(ids,p[:2]))
    m=dict(cutoff=n,geometry=np.r_[[noons.get(k,p[:2].mean()) for k in SITES],p[2:]])
    G,c,harm=proxy_raw(train,m)
    m['irr']=observed_bounds(G,c)
    F,r,_,_,_=decompose(train,m)
    m['bounds']=fit_limits(F.reshape(2,n,96))
    v,a=observed(train,m)
    gm=GaussianMixture(3,random_state=17,n_init=10).fit(a)
    if not gm.converged_:raise RuntimeError("state mixture")
    order=np.argsort(gm.means_[:,0])
    m['gmm']=(gm.means_[order],gm.covariances_[order],gm.weights_[order])
    labels=np.argsort(order)[gm.predict(a)]
    assert np.array_equal(labels,classify(m,a))
    m['thermal']=fit_temperature(train,m,labels,v,F,r,c,harm)
    q,X,_,_,w,_=forecast(train,m)
    sites=train.site.iloc[::96].to_numpy()
    m['transitions']={}
    for site in ids:
        z=labels[sites==site]
        m['transitions'][site]=np.bincount(3*z[:-1]+z[1:],minlength=9).reshape(3,3)+.5
    strong=int(np.argmax(m['gmm'][0][:,1]))
    lag=np.arange(1,34)
    W=w[labels==strong]
    semi=np.array([.5*np.mean((W[:,k:]-W[:,:-k])**2) for k in lag])
    varfit=least_squares(lambda x:x[0]**2*(1-x[1]**lag)-semi,[.5,.85],bounds=([0,0],[4,.9999]))
    if not varfit.success:raise RuntimeError(varfit.message)
    rho=varfit.x[1]
    coeff=[]; sd=[]; gaussians=[]; covar=[]
    for k in range(3):
        ix=(labels==k)
        mask=ix[:,None]&np.isfinite(v)
        b=np.linalg.lstsq(X[mask],v[mask],rcond=None)[0]
        coeff.append(b)
        sd.append((v[mask]-X[mask]@b).std())
        gaussians.append((q[ix].mean(0),np.cov(q[ix].T)))
        if with_joint:
            par,center=fit_joint(v[ix],w[ix])
            covar.append((par,center[0],center[-1]))
    mask=(labels==strong)[:,None]&np.isfinite(v)
    gain=np.linalg.lstsq(gls_x(w,rho)[mask],v[mask],rcond=None)[0]
    m.update(counts=np.bincount(labels,minlength=3),strong=strong,ar_rho=rho,gain=gain,
             coefficients=np.array(coeff).T,scale=np.array(sd),forecast_gauss=gaussians,
             power=power_fit(train),covar=covar)
    return m


def nested(train, diagnostics=None):
    """Each submodel sees exactly the prefix ending at start, never the outer tail."""
    end=len(train)//192
    rows=[];folds=[]
    for first,last in [(60,90),(90,181),(181,273),(273,365)]:
        if first>=end:break
        last=min(end,last)
        subset=train[train.time.dt.dayofyear<=first].copy()
        m=fit_core(subset)
        folds.append(dict(start=first+1,stop=last,training_rows=len(subset),params=m))
        for site,g in train.groupby('site'):
            for day in range(first+1,last+1):
                i=(day-1)*96
                h=g.iloc[i-672:i].copy()
                f=g.iloc[i:i+96,:5].copy()
                s=latent_day(m,h,f)
                y=g.power_mw.iloc[i:i+96].to_numpy()/f.capacity_mw.to_numpy()
                if diagnostics is not None:diagnostics(m,h,f,s,y)
                if s['prob'][0]>.5:
                    e=s['e']
                    rows.append([s['spread'],(y-s['base'])@e/(e@e)])
    return residual_fit(rows),folds


