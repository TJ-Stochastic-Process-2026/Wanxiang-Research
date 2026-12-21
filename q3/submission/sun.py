"""Prefix fitting adapted from mechanism/solar_identification.py. No file I/O."""
import numpy as np
from scipy.optimize import least_squares, minimize
HOUR=np.arange(96)/4
DAYS=np.arange(1,366)

def basis(p, days=DAYS):
    mu = np.array(p[:3])[:,None,None]
    length = p[3] + p[4]*np.cos(2*np.pi*(days-p[5])/365)
    phase = np.pi*(HOUR - mu)/length[None,:,None]
    b = np.maximum(np.cos(phase),0)
    b[b < 1e-10] = 0  # 恰落在日界的离散时刻
    harmonic = p[7]*np.cos(2*np.pi*(HOUR-p[8])/24)
    return b**p[6], harmonic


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
    initial=np.clip(initial,[10,10,10,10,0,120,.5,3,12],[14,14,14,14,4,220,2.,7,16])
    res = least_squares(errors,initial,xtol=1e-11,ftol=1e-11,x_scale='jac',
                        bounds=([10,10,10,10,0,120,.5,3,12],[14,14,14,14,4,220,2.,7,16]))
    if not res.success:
        raise RuntimeError(res.message)
    return initial,res.x


def fit_limits(y):
    """估计 y 的上下界。假设逐日 logit 变换后的增量近似同方差高斯。
    对每站日单独剖面化均值方差并加上变量变换雅可比。这里是近似似然。
    """
    def score(par):
        low, high = par
        a, b = y-low, high-y
        x = np.log(a/b)
        log_inv_jac = np.log(a*b/(high-low))
        var = np.diff(x,axis=2).var(axis=-1)
        return (.5*np.log(var)+log_inv_jac[:,:,1:].mean(-1)).mean()
    res = minimize(score,[y.min()-.01,y.max()+.01],bounds=[(y.min()-1,y.min()-1e-7),(y.max()+1e-7,y.max()+1)],
                   method='Nelder-Mead',tol=1e-9,options={'maxiter':2000})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x
