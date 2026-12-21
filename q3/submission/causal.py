"""Single-case predictions and nested prefix residual learning, without file or network access."""
import numpy as np
from scipy.special import softmax, expit, ndtr, ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from estimate import (fit_core, conditional_terms, classify, logpdf, forecast,
                      observed, gls_x, SITES)

BRANCHES=('GLS','MC_joint','Combo','MC_regression')
COLUMNS=['site','time','capacity_mw','nwp_ghi','nwp_temp']


def latent_day(core,h,f):
    assert len(h)==672 and f.columns.tolist()==COLUMNS and len(f)==96
    assert h.time.iloc[-1]+np.timedelta64(15,'m')==f.time.iloc[0]
    assert h.site.nunique()==f.site.nunique()==1 and h.site.iloc[0]==f.site.iloc[0]
    v,a=observed(h,core)
    states=classify(core,a)
    site=f.site.iloc[0]
    q,X,env,temp,w,angle=forecast(f,core)
    loglike=np.array([logpdf(q[0],u,cov) for u,cov in core['forecast_gauss']])
    prior=core['transitions'][site][states[-1]]
    prob=softmax(loglike+np.log(prior))
    mu=X[0]@core['coefficients']
    mu[:,core['strong']]=gls_x(w,core['ar_rho'])[0]@core['gain']
    lo,hi=np.full(96,-12.),np.full(96,12.)
    for _ in range(28):
        mid=(lo+hi)/2
        small=ndtr((mid[:,None]-mu)/core['scale'])@prob<.5
        lo,hi=np.where(small,mid,lo),np.where(small,hi,mid)
    latent=(lo+hi)/2
    cloud=expit(latent)
    e=env[0]/1000
    g=e*(1-(1-core['irr'][2])*cloud)
    b,eta,_,_=core['power']
    power=lambda t:np.clip(eta[site]*g*(1-b[0]*(t-25)-b[1]*g),0,1)
    th=core['thermal']
    shrink=th[7]**2/(th[6]**2+th[7]**2)
    span=core['bounds'][1]-core['bounds'][0]
    corrected=temp[0]+span*(expit(w[0])-cloud)+shrink*(prob@th[:3]-q[0,2])
    return dict(base=power(temp[0]),temperature=power(corrected),prob=prob,
                state=states,latent=latent,mu=mu,w=w[0],q=q[0],e=e,
                angle=angle[0],spread=np.diff(w[0]).std(),v=v,a=a)


def sample(core,s,f,branch,terms):
    joint=branch=='MC_joint'
    seed,exponent=(1907,13) if joint else (813,12)
    site=f.site.iloc[0]
    day=f.time.iloc[0].toordinal()
    seed=int(np.random.SeedSequence([seed,day,SITES.index(site)]).generate_state(1)[0])
    u=qmc.Sobol(5,scramble=True,seed=seed).random_base2(exponent)
    z=np.searchsorted(np.cumsum(s['prob']),u[:,0]).clip(0,2)
    noise=ndtri(u[:,1:].clip(1e-12,1-1e-12)).T
    if joint:
        means=np.column_stack([a+(s['w']-b)@K for (_,a,b),(K,std) in zip(core['covar'],terms)])
        sd=np.column_stack([std for _,std in terms])
    else:
        means=s['mu']
        sd=np.broadcast_to(core['scale'],means.shape)
    ix=np.flatnonzero(s['e']>0)
    row=ix[:,None],z[None,:]
    cloud=expit(means[row]+sd[row]*noise[0])
    th=core['thermal']
    weight=th[6]**2/(th[6]**2+th[7]**2)
    temp=th[z]+th[3]*np.cos(s['angle'])+weight*(s['q'][2]-th[z])
    temp+=np.sqrt(1/(1/th[6]**2+1/th[7]**2)+th[5]**2)*noise[1]
    p=core['geometry']
    harmonic=p[7]*np.cos(2*np.pi*(ix/4-p[8])/24)
    t=temp[None,:]+harmonic[:,None]-(core['bounds'][1]-core['bounds'][0])*cloud
    g=s['e'][ix,None]*(1-(1-core['irr'][2])*cloud)
    b,eta,day_sd,point_sd=core['power']
    mult=(1+day_sd*noise[2])*(1+point_sd*noise[3])
    y=eta[site]*g*(1-b[0]*(t-25)-b[1]*g)*mult
    pred=np.zeros(96)
    pred[ix]=np.median(np.clip(y,0,1),axis=1)
    return pred


def residual_fit(rows):
    if len(rows)<20:return (0.,1.,0.,len(rows))
    x,y=np.array(rows).T
    scale=max(x.std(),1e-8)
    beta=np.mean(y*np.clip((x-x.mean())/scale,-3,3))
    return (x.mean(),scale,beta,len(rows))


def nested(train, diagnostics=None):
    """Each submodel sees exactly the prefix ending at start, never the outer tail."""
    end=len(train)//288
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


@threadpool_limits.wrap(limits=1)
def fit(train,method='all',diagnostics=None):
    train=train.sort_values(['site','time']).reset_index(drop=True)
    assert method in (*BRANCHES,'all')
    m=fit_core(train,method in ('all','MC_joint'))
    terms=[conditional_terms(par) for par,_,_ in m['covar']]
    combo,nest=nested(train,diagnostics) if method in ('all','Combo') else (None,[])
    return dict(core=m,terms=terms,combo=combo,nested=nest,method=method)


def evaluate(model,history,forecast_frame):
    m=model['core']
    s=latent_day(m,history,forecast_frame)
    methods=BRANCHES if model['method']=='all' else (model['method'],)
    out={}
    for branch in methods:
        if branch=='GLS':p=s['base']
        elif branch=='Combo':
            avg,sd,beta,_=model['combo']
            z=np.clip((s['spread']-avg)/sd,-3,3)
            p=s['temperature']+.5*beta*s['prob'][0]*z*s['e']
        else:p=sample(m,s,forecast_frame,branch,model['terms'])
        out[branch]=np.clip(p,0,1)*forecast_frame.capacity_mw.to_numpy()
    return out,s


@threadpool_limits.wrap(limits=1)
def predict(model,history,forecast):
    pred,_=evaluate(model,history,forecast)
    return pred[model['method']]
