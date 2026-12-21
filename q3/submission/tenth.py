"""Daily Support/Guard choices. Training examples are produced by forward splits only."""
import numpy as np
from scipy.special import ndtr, logit
from threadpoolctl import threadpool_limits
import third, sixth, eighth, ninth, causal


DECISIONS=('Half','PathPick','Hedge','Recall','Twin','Pool','Own','Step')
QUAD={n:np.polynomial.legendre.leggauss(n) for n in (12,24)}


def endpoint(model,h,f,inner=False):
    m=model['core']
    site=f.site.iloc[0]
    if site not in model['sites']:
        m=third.transfer_core(m,h,f)
    assert m['strong']==1
    s=causal.latent_day(m,h,f)
    low=bool(s['prob'].max()<sixth.CUT)
    if inner and not low:
        return None
    s['T']=f.nwp_temp.to_numpy()
    old=third.probabilities(model,m,site,s)
    pp,tr=sixth.probabilities(model,m,site,s,old)
    n,w=eighth.support_probability(model,m,s,site,pp)
    ninth.guard(pp)
    info=sixth.action_inputs(model,m,site,s)
    tr.update(info)
    take={} if inner else {'AllM':pp['P']}
    if low:
        take.update(Support=pp['Support'],Guard=pp['Guard'])
    rows=sixth.solve(m,site,s,info,take,5)
    if not low:
        rows.update(Support=rows['AllM'],Guard=rows['AllM'])
    return m,s,pp,tr,rows,dict(low=low,n_support=n,weight=w)


@threadpool_limits.wrap(limits=1)
def fit(train):
    """No outer observations are used to form the forecast for an inner date."""
    data=train.sort_values(['site','time']).reset_index(drop=True)
    full=sixth.fit(data)
    end=full['core']['cutoff']
    bank=[]
    for a,b in [(60,90),(90,181),(181,273)]:
        if end<=a:
            break
        prefix=data.loc[data.time.dt.dayofyear<=a].copy()
        base=sixth.fit(prefix)
        assert base['core']['cutoff']==a and base['sites']==full['sites']
        for site,frame in data.groupby('site'):
            for day in range(a+1,min(b,end)+1):
                i=(day-1)*96
                h=frame.iloc[i-672:i].reset_index(drop=True)
                f=frame.iloc[i:i+96,:5].reset_index(drop=True)
                assert prefix.time.max()<f.time.iloc[0] and f.time.iloc[0].dayofyear==day
                pair=endpoint(base,h,f,inner=True)
                if pair is None:
                    continue
                _,s,pp,_,rows,_=pair
                cap=f.capacity_mw.to_numpy()
                left=rows['Support']*cap
                right=rows['Guard']*cap
                truth=frame.power_mw.iloc[i:i+96].to_numpy()
                loss_s=100*np.mean(abs(left-truth)/cap)
                loss_g=100*np.mean(abs(right-truth)/cap)
                dist=100*np.mean(abs(left-right)/cap)
                response=float(np.clip((loss_s-loss_g)/dist,-1,1)) if dist>0 else 0.
                bank.append(dict(site=site,day=day,cut=a,yesterday=int(s['state'][-1]),
                                 Support=pp['Support'],Path=pp['Path'],ls=loss_s,lg=loss_g,distance=dist,u=response))
    full['history10']=bank
    return full


def history_weights(bank,pp,yesterday,site):
    similarity=[];values=[];same=[]
    for item in bank:
        similarity.append((1. if item['yesterday']==yesterday else .5)*
            np.sqrt(pp['Support']*item['Support']).sum()*np.sqrt(pp['Path']*item['Path']).sum())
        values.append(item['u'])
        same.append(float(item['site']==site))
    k=np.asarray(similarity,dtype=float)
    u=np.asarray(values,dtype=float)
    local=k*np.asarray(same,dtype=float)
    mass=k.sum()
    def mean(weight):
        return .5+.5*(weight@u)/(2.+weight.sum())
    return mean(k),mean(np.ones(len(k))),mean(local),mass,local.sum(),mass**2/(k@k) if mass>0 else 0.


def component_risks(m,site,s,info,left,right,degree):
    """Risk of G minus S in percentage points, by conditional component."""
    idx=np.flatnonzero((s['e']>0)&(left!=right))
    if not len(idx):
        return np.zeros(3)
    e=s['e'][idx,None,None]
    temp,day,point,weight=sixth.RULES[5]
    beta,eta,d_sd,p_sd=m['power']
    ell=1-m['irr'][2]
    span=m['bounds'][1]-m['bounds'][0]
    t0=info['loc'][None,:,None]+info['harmonic'][idx,None,None]+info['t_sd']*temp
    gain=eta[site]*e*(1+d_sd*day)*(1+p_sd*point)
    a=1-beta[0]*(t0-25)-beta[1]*e
    b=beta[0]*span+beta[1]*ell*e
    slope=ell*a-b
    curve=ell*b
    shift=info['offset'][idx,None,None]*sixth.EYE[0][None,:,None]
    mu=info['mu'][idx,:,None]
    sd=m['scale'][None,:,None]
    gap=right[idx]-left[idx]
    nodes,w=QUAD[degree]
    result=np.zeros(3)
    for u,v in zip(nodes,w):
        x=left[idx]+(.5+.5*u)*gap
        r=np.clip(a-(x[:,None,None]-shift)/gain,0,slope+curve)
        c=np.clip(2*r/(slope+np.sqrt(slope**2+4*curve*r)),0,1)
        cdf=ndtr((mu-logit(c))/sd)@weight
        result+=v*(gap@(cdf-.5))
    return result*(100./96)


def choose(risks,pp):
    ds,dg,dp=(pp[k]@risks for k in ('Support','Guard','Path'))
    def regret(values):
        a=max(0.,max(values))
        b=max(0.,-min(values))
        return b/(a+b) if a+b>0 else .5
    return (.5-.5*np.sign(dp),regret([ds,dg,dp]),regret([ds,dg]),ds,dg,dp)


def mix(a,b,w):
    if w==0:return a.copy()
    if w==1:return b.copy()
    return a+w*(b-a)


@threadpool_limits.wrap(limits=1)
def evaluate(model,h,f,requested=None):
    site=f.site.iloc[0]
    cap=f.capacity_mw.to_numpy()
    m,s,pp,tr,rows,meta=endpoint(model,h,f)
    left=rows['Support'];right=rows['Guard']
    x=left*cap;y=right*cap
    historical=model.get('history10',[])
    active=meta['low']
    one=two=np.zeros(3)
    if active and requested not in ('Half','Recall'):
        one=component_risks(m,site,s,tr,left,right,12)
        if not requested:
            two=component_risks(m,site,s,tr,left,right,24)
    pick,hedge,twin,ds,dg,dp=choose(one,pp)
    recall,pool,own,mass,same,ess=history_weights(historical,pp,s['state'][-1],site)
    weights=dict(Half=.5,PathPick=pick,Hedge=hedge,Recall=recall,Twin=twin,
                 Pool=pool,Own=own,Step=.5+.5*np.sign(recall-.5))
    if not active:
        weights={k:.5 for k in DECISIONS}
    if requested:
        return mix(x,y,weights[requested])
    baseline,_,old=third.evaluate(model,h,f)
    results={k:baseline[k] for k in ('VP','GLS','Combo')}
    results.update({k:v*cap for k,v in rows.items()})
    results.update({k:mix(x,y,w) for k,w in weights.items()})
    meta.update(old)
    meta.update({'w_'+k:v for k,v in weights.items()})
    meta.update(count=len(historical),mass=mass,local_mass=same,ess=ess,ds=ds,dg=dg,dp=dp,
                move=100*np.mean(abs(y-x)/cap))
    tr.update(risk12=one,risk24=two)
    return results,pp,meta,tr
