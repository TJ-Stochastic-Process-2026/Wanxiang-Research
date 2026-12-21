"""Causal extensions to the locked stage-2 estimator. No sample state or file I/O."""
import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import expit, softmax, ndtr, gammaln
from threadpoolctl import threadpool_limits
import causal
import two
from estimate import gls_x, classify, forecast, logpdf, observed, matrix, SITES, HOUR

BRANCHES=('GLS','Combo','Soft','S','V','P','SV','SP','VP','SVP')


def summaries(w,T,rho):
    """GLS level, log innovation RMS and deseasonalized daily temperature."""
    mean=gls_x(w,rho)[:,0,1]
    dev=w-mean[:,None]
    e=dev[:,1:]-rho*dev[:,:-1]
    norm=(dev[:,0]**2+(e**2).sum(1)/(1-rho**2))/95
    return np.c_[mean,.5*np.log(np.maximum(norm,1e-16)),T]


def emission_fit(z,labels):
    parts=[]
    for k in range(3):
        u=z[labels==k]
        n=len(u)
        if n<3:raise ValueError('insufficient state support')
        # Predictive Student t for unknown location and variance of each coordinate.
        parts.append((n-1,u.mean(0),np.maximum(1e-8,u.std(0,ddof=1)*np.sqrt(1+1/n))))
    return parts


def t_logpdf(z,params):
    values=[]
    for df,mean,scale in params:
        u=(z-mean)/scale
        v=gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi)-np.log(scale)
        values.append(np.sum(v-.5*(df+1)*np.log1p(u*u/df)))
    return np.asarray(values)


def feasible_gls(m,w,v):
    """Whiten daily AR errors, then remove their random intercept by Woodbury."""
    x=gls_x(w,m['ar_rho'])
    r=v-x@m['gain']
    lag=np.arange(1,34)
    semi=np.array([np.nanmean((r[:,h:]-r[:,:-h])**2)/2 for h in lag])
    res=least_squares(lambda z:(z[0]**2*(1-z[1]**lag)-semi)/np.sqrt(lag),
                      [1.,.7],bounds=([.01,0],[10,.999]))
    if not res.success:raise RuntimeError(res.message)
    sd,rho=res.x
    lens=np.isfinite(r).sum(1)
    contribution=[]
    for n in lens:
        k=np.arange(1,n)
        contribution.append(sd**2*(n+2*np.sum((n-k)*rho**k))/n**2)
    tau2=max(0.,np.var(np.nanmean(r,1),ddof=1)-np.mean(contribution))
    gram=np.zeros((4,4))
    for design,response in zip(x,v):
        ok=np.flatnonzero(np.isfinite(response))
        assert len(ok)>1 and (np.diff(ok)==1).all()
        rows=np.c_[design[ok],response[ok]]
        B=np.vstack((rows[:1],(rows[1:]-rho*rows[:-1])/np.sqrt(1-rho**2)))/sd
        h=B[:,0]
        cross=h@B
        gram+=B.T@B-tau2*np.outer(cross,cross)/(1+tau2*(h@h))
    b=np.linalg.solve(gram[:3,:3],gram[:3,3])
    return dict(raw=b,gain=(b+m['gain'])/2,sd=sd,rho=rho,tau2=tau2,
                information=gram,days=len(w))


@threadpool_limits.wrap(limits=1)
def fit(train):
    train=train.sort_values(['site','time']).reset_index(drop=True)
    ids=sorted(train.site.unique())
    assert len(ids) in (2,3) and set(ids)<=set(SITES)
    archive=[]
    def trace(m,h,f,s,y):
        if s['prob'][0]>.5:
            e=s['e']
            archive.append((f.site.iloc[0],s['spread'],(y-s['base'])@e/(e@e),
                            m['cutoff'],f.time.iloc[0].dayofyear))
    if len(ids)==3:
        original=causal.fit(train,'Combo',trace)
        m=original['core'];combo=original['combo'];folds=original['nested']
    else:
        m=two.fit_core(train)
        combo,folds=two.nested(train,trace)
    assert all(a in ids and b<d<=m['cutoff'] for a,_,_,b,d in archive)
    assert len(archive)==combo[-1]
    v,a=observed(train,m)
    labels=classify(m,a)
    q,_,_,_,w,_=forecast(train,m)
    emission=emission_fit(summaries(w,q[:,2],m['ar_rho']),labels)
    strong=labels==m['strong']
    vol=feasible_gls(m,w[strong],v[strong])
    mean,sd,beta,_=combo
    slopes={}
    for site in ids:
        values=[y*np.clip((x-mean)/sd,-3,3) for k,x,y,_,_ in archive if k==site]
        n=len(values)
        local=(sum(values)+60*beta)/(n+60) if len(archive)>=20 else 0.
        slopes[site]=(n,float(local))
    return dict(core=m,combo=combo,nested=folds,eligible=archive,sites=ids,
                student=emission,vol=vol,slopes=slopes)


def transfer_core(core,h,f):
    """Source-only parameters and strictly case-local inference for the missing site."""
    site=f.site.iloc[0]
    g=np.vstack([matrix(h,'nwp_ghi'),matrix(f,'nwp_ghi')])
    t=np.vstack([matrix(h,'nwp_temp'),matrix(f,'nwp_temp')])
    d=np.r_[h.time.iloc[::96].dt.dayofyear.to_numpy(),f.time.iloc[0].dayofyear]
    p=core['geometry'].copy()
    length=p[3]+p[4]*np.cos(2*np.pi*(d-p[5])/365)
    temp=t-p[7]*np.cos(2*np.pi*(HOUR-p[8])/24)
    def loss(noon):
        z=np.maximum(np.cos(np.pi*(HOUR-noon)/length[:,None]),0)**p[6]
        z2=z**2
        mean=(temp*z2).sum(1)/z2.sum(1)
        x=z*(temp-mean[:,None])
        alpha=(z*g).sum(1)/z2.sum(1)
        beta=(x*g).sum(1)/np.maximum((x*x).sum(1),1e-14)
        return np.sum((g-alpha[:,None]*z-beta[:,None]*x)**2)
    noon=minimize_scalar(loss,bounds=(10,14),method='bounded',options={'xatol':1e-10})
    if not noon.success:raise RuntimeError(noon.message)
    p[SITES.index(site)]=noon.x
    b,eta,daily,point=core['power']
    sun=matrix(h,'lmd_ghi')/1000
    tactual=matrix(h,'lmd_temp')
    ratio=matrix(h,'power_mw')/matrix(h,'capacity_mw')
    g0=sun*(1-b[0]*(tactual-25)-b[1]*sun)
    eff=np.nanmean(np.nanmean(ratio/np.where((sun>.005)&(ratio>0),g0,np.nan),1))
    pooled=sum(x-.5 for x in core['transitions'].values())+.5
    return {**core,'geometry':p,'power':(b,{**eta,site:eff},daily,point),
            'transitions':{**core['transitions'],site:pooled}}


def normalize(x):
    return x/x.sum(1,keepdims=True)


def probabilities(model,m,site,s):
    counts=m['transitions'][site]
    if site in model['sites']:
        other=sum(x-.5 for k,x in m['transitions'].items() if k!=site)+.5
        pool=counts+6*normalize(other)
    else:
        a=s['state']
        obs=np.bincount(3*a[:-1]+a[1:],minlength=9).reshape(3,3)
        pool=6*normalize(counts)+obs
    row=s['state'][-1]
    gauss=np.array([logpdf(s['q'],mean,cov) for mean,cov in m['forecast_gauss']])
    z=summaries(s['w'][None,:],np.array([s['q'][2]]),m['ar_rho'])[0]
    t=t_logpdf(z,model['student'])
    base=np.log(counts[row]);alt=np.log(pool[row])
    pg=s['prob']
    assert np.max(abs(pg-softmax(gauss+base)))<1e-12
    altpg=softmax(gauss+alt)
    return {'Base':pg,'Soft':softmax((gauss+base)/1.25),
            'S':(pg+softmax(t+base))/2,'P':altpg,'SP':(altpg+softmax(t+alt))/2}


def convert(m,s,prob,mu,eta):
    lo,hi=np.full(96,-12.),np.full(96,12.)
    for _ in range(28):
        mid=(lo+hi)/2
        left=ndtr((mid[:,None]-mu)/m['scale'])@prob<.5
        lo,hi=np.where(left,mid,lo),np.where(left,hi,mid)
    cloud=expit((lo+hi)/2)
    g=s['e']*(1-(1-m['irr'][2])*cloud)
    b=m['power'][0]
    th=m['thermal']
    weight=th[7]**2/(th[6]**2+th[7]**2)
    delta=(m['bounds'][1]-m['bounds'][0])*(expit(s['w'])-cloud)+weight*(prob@th[:3]-s['q'][2])
    return np.clip(eta*g*(1-b[0]*(s['T']+delta-25)-b[1]*g),0,1)


def evaluate(model,h,f,only=False):
    m=model['core']
    site=f.site.iloc[0]
    if site not in model['sites']:m=transfer_core(m,h,f)
    s=causal.latent_day(m,h,f)
    s['T']=f.nwp_temp.to_numpy()
    pp=probabilities(model,m,site,s)
    mean,sd,beta,_=model['combo']
    local=model['slopes'].get(site,(0,beta))[1]
    z=np.clip((s['spread']-mean)/sd,-3,3)
    eta=m['power'][1][site]
    updated=s['mu'].copy()
    updated[:,m['strong']]=gls_x(s['w'][None,:],m['ar_rho'])[0]@model['vol']['gain']
    cap=f.capacity_mw.to_numpy()
    out={'GLS':s['base']*cap}
    for name in (['SVP'] if only else BRANCHES[1:]):
        key='Soft' if name=='Soft' else ''.join(k for k in 'SP' if k in name) or 'Base'
        prob=pp[key]
        b=local if 'P' in name else beta
        temp=s['temperature'] if name=='Combo' else convert(m,s,prob,updated if 'V' in name else s['mu'],eta)
        out[name]=np.clip(temp+.5*b*prob[0]*z*s['e'],0,1)*cap
    return out,pp,dict(noon=m['geometry'][SITES.index(site)],eta=eta,strong=m['strong'],yesterday=int(s['state'][-1]),
                       spread=s['spread'],training_days=m['cutoff'])


@threadpool_limits.wrap(limits=1)
def predict(models,history,forecast):
    return evaluate(models,history,forecast,only=True)[0]['SVP']
