"""Parameter estimation on a supplied prefix only. All rows are complete site-days."""
import numpy as np
from scipy.special import logit, expit
from scipy.optimize import minimize, least_squares
from scipy.ndimage import uniform_filter1d
from sklearn.mixture import GaussianMixture
from sun import identify, fit_limits
from joint import fit_joint, kernel
from power import power_fit

HOUR = np.arange(96)/4
SITES = "ABC"
EPS = 1e-6


def matrix(df, column):
    return df[column].to_numpy(float).reshape(-1,96)


def geometry(df, model):
    p = model['geometry']
    days = df.time.iloc[::96].dt.dayofyear.to_numpy()
    angle = 2*np.pi*(days - p[5])/365
    c = np.cos(angle)
    noon = df.site.iloc[::96].map(dict(zip(SITES,p[:3]))).to_numpy()
    theta = np.pi*(HOUR-noon[:,None])/(p[3]+p[4]*c[:,None])
    B = np.where(abs(theta)<np.pi/2-1e-10, np.maximum(np.cos(theta),0)**p[6],0)
    harmonic = p[7]*np.cos(2*np.pi*(HOUR-p[8])/24)
    return c, B, harmonic, angle


def observed_bounds(g, c):
    """Per-day logit increment profile likelihood with the transformation Jacobian.
    Scale the seasonal slope and enforce support with a positive upper margin.
    """
    z = np.nanmax(g,1)
    floor = np.nanmin(g,1)
    valid = np.isfinite(g[:,1:]) & np.isfinite(g[:,:-1])
    def transform(x):
        slope, margin, low_rel = x
        base = np.max(z/(1+slope*c))*(1+margin)
        hi = base*(1+slope*c)
        return base, slope*base, low_rel*np.min(floor/hi)
    def loss(x):
        a,b,low = transform(x)
        hi = (a+b*c)[:,None]
        t = g-low*hi
        u = hi-g
        v = np.log(t/u)
        var = np.nanvar(np.diff(v,axis=1),axis=1)
        ln = np.where(valid,np.log((t*u/(hi*(1-low)))[:,1:]),np.nan)
        return np.mean(.5*np.log(np.maximum(var,1e-16))+np.nanmean(ln,1))
    # Initial slope from the prefix maxima. Boundaries are physical, not full-year estimates.
    a,b = np.linalg.lstsq(np.c_[np.ones(len(c)),c],z,rcond=None)[0]
    start = [np.clip(b/max(a,1),.01,.9),.02,.9]
    opt = minimize(loss,start,method='Nelder-Mead',
                   bounds=[(0,.95),(1e-7,1),(0,1-1e-7)],
                   options={'maxiter':2000,'xatol':1e-10,'fatol':1e-10})
    if not opt.success:raise RuntimeError(opt.message)
    return np.array(transform(opt.x))


def proxy_raw(df, m):
    c,B,harm,angle = geometry(df,m)
    G = matrix(df,'lmd_ghi')/np.where(B>.06**m['geometry'][6],B,np.nan)
    return G,c,harm


def observed(df, m):
    G,c,harm = proxy_raw(df,m)
    intercept,slope,low = m['irr']
    u = (1-G/(intercept+slope*c[:,None]))/(1-low)
    v = logit(np.clip(u,EPS,1-EPS))
    a = np.c_[np.nanmean(v,1),np.log(np.maximum(1e-7,np.nanstd(np.diff(v),1)))]
    return v,a


def decompose(df, m):
    c,B,harm,angle = geometry(df,m)
    r = matrix(df,'nwp_temp')-harm
    y = matrix(df,'nwp_ghi')/np.where(B>.04,B,np.nan)
    x = np.where(B>.04,r,np.nan)
    mean = lambda a:np.nanmean(a,1,keepdims=True)
    xc = x-mean(x)
    k = mean(xc*y)/np.maximum(mean(xc**2),1e-14)
    return r+mean(y)/np.maximum(k,1e-8)-mean(x),r,c,B,angle


def forecast(df,m):
    f,r,c,B,angle = decompose(df,m)
    low,hi = m['bounds']
    u = np.clip((hi-f)/(hi-low),EPS,1-EPS)
    latent = logit(u)
    mean = latent.mean(1,keepdims=True)
    diag = np.c_[mean,np.log(np.maximum(1e-7,np.diff(latent,axis=1).std(1))),
                 (r+(hi-low)*u).mean(1)-m['thermal'][3]*c]
    X = np.stack([np.ones_like(latent),np.broadcast_to(mean,latent.shape),latent-mean,
                  uniform_filter1d(latent,17,axis=1)-mean],-1)
    env = (m['irr'][0]+m['irr'][1]*c[:,None])*B
    return diag,X,env,matrix(df,'nwp_temp'),latent,angle


def fit_temperature(df,m,labels,v,F,r,c,harm):
    """Daily shared random intercept plus AR residual and forecast offset.
    Profile from mechanism/temperature.py, fit entirely on this prefix.
    """
    lo,hi=m['bounds']
    U = matrix(df,'lmd_temp')-harm+(hi-lo)*expit(v)
    M = np.isfinite(U)
    n = M.sum(1)
    first = M.argmax(1)
    fc = (r+(hi-lo)*np.clip((hi-F)/(hi-lo),EPS,1-EPS)).mean(1)
    design = np.c_[np.eye(3)[labels],c]
    means = np.nanmean(U,1)
    b = np.linalg.lstsq(design,means,rcond=None)[0]
    def obj(p):
        mu = design@p[:4]
        rho,sd,jd,je = p[4:]
        var = sd**2*(1-rho**2)
        residual = U-mu[:,None]
        f = fc-mu
        y0 = residual[np.arange(len(fc)),first]
        y1 = residual[:,1:]-rho*residual[:,:-1]
        a = 1/jd**2+1/je**2+1/sd**2+(n-1)*(1-rho)**2/var
        z = f/je**2+y0/sd**2+(1-rho)*np.nansum(y1,axis=1)/var
        q = f**2/je**2+y0**2/sd**2+np.nansum(y1**2,axis=1)/var
        det = np.log(jd**2*a)+np.log(je**2)+np.log(sd**2)+(n-1)*np.log(var)
        return (.5*(det+q-z*z/a)).mean()
    init = np.r_[b,.7,1.,np.std(means-design@b),np.std(fc-means)]
    ans = minimize(obj,init,method='L-BFGS-B',bounds=[(-60,60)]*4+
                   [(.01,.995),(.01,10),(.01,25),(.01,25)],
                   options={'maxiter':1500,'ftol':1e-12,'maxls':80})
    if not ans.success:raise RuntimeError(ans.message)
    return ans.x


def gls_x(w,rho):
    v = ((1-rho)*w.sum(1,keepdims=True)+rho*(w[:,:1]+w[:,-1:]))/((1-rho)*96+2*rho)
    return np.stack([np.ones_like(w),np.broadcast_to(v,w.shape),w-v],-1)


def conditional_terms(par):
    a,b,s,fast,noise,r,u,v=par
    K=kernel(par)
    h=np.abs(np.subtract.outer(np.arange(96),np.arange(96)))
    var=a+s+fast-np.diag((a+s*r**h)@K)
    if var.min() < -1e-7:raise ValueError('negative conditional variance')
    return K,np.sqrt(var.clip(0))


def fit_core(train, with_joint=False):
    n = len(train)//(3*96)
    assert train.site.iloc[::96].tolist()==[s for s in SITES for _ in range(n)]
    assert np.array_equal(train.time.iloc[::96].dt.dayofyear,np.tile(np.arange(1,n+1),3))
    assert all((g.time.diff().iloc[1:]==np.timedelta64(15,'m')).all() for _,g in train.groupby('site'))
    g,t=(matrix(train,k).reshape(3,n,96) for k in ['nwp_ghi','nwp_temp'])
    _,p=identify(g,t,n)
    m=dict(cutoff=n,geometry=p)
    G,c,harm=proxy_raw(train,m)
    m['irr']=observed_bounds(G,c)
    F,r,_,_,_=decompose(train,m)
    m['bounds']=fit_limits(F.reshape(3,n,96))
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
    for site in SITES:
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


def logpdf(x,mean,cov):
    d=x-mean
    L=np.linalg.cholesky(cov)
    y=np.linalg.solve(L,d.T)
    return -.5*(y*y).sum(axis=0)-np.log(np.diag(L)).sum()


def classify(m,x):
    means,cov,weights=m['gmm']
    return np.stack([logpdf(x,a,b)+np.log(w) for a,b,w in zip(means,cov,weights)],1).argmax(1)
