"""Stage nine. Conditional daily efficiency dispersion and posterior odds pooling."""
import numpy as np
from scipy.special import ndtr, logit
from threadpoolctl import threadpool_limits
import estimate, causal, third, sixth, eighth

def moments(frame, beta):
    g=frame.lmd_ghi.to_numpy().reshape(-1,96)/1000
    t=frame.lmd_temp.to_numpy().reshape(-1,96)
    y=(frame.power_mw/frame.capacity_mw).to_numpy().reshape(-1,96)
    keep=(g>.005)&(y>0)
    n=keep.sum(1)
    assert np.all(n>0)
    base=g*(1-beta[0]*(t-25)-beta[1]*g)
    return np.nanmean(y/np.where(keep,base,np.nan),axis=1),n

@threadpool_limits.wrap(limits=1)
def fit(train):
    train=train.sort_values(['site','time']).reset_index(drop=True)
    models=sixth.fit(train)
    m=models['core']
    b,eta,day,point=m['power']
    s=train.site.iloc[::96].to_numpy()
    y,n=moments(train,b)
    z=estimate.classify(m,estimate.observed(train,m)[1])
    cut=m['cutoff']
    r=y/np.array([eta[k] for k in s])
    a=cut/(cut-1)*(r-1)**2-point**2/n
    def pool(ids,prior):
        counts=np.bincount(z[ids],minlength=3)
        total=np.bincount(z[ids],weights=a[ids],minlength=3)
        return np.maximum(0,(total+30*prior)/(counts+30)),counts
    common,number=pool(np.ones(len(s),dtype=bool),day**2)
    local={};unc={};num={}
    for k in models['sites']:
        take=s==k
        assert take.sum()==cut
        local[k],num[k]=pool(take,common)
        unc[k]=(day**2+point**2*np.mean(1/n[take]))/cut
    models['daily9']=dict(common=common,counts=number,local=local,unc=unc,local_counts=num,
                           ratio=r,label=z,points=n,corrected=a)
    return models

def variance(models,site,history):
    q=models['daily9']
    if site in q['local']:
        return q['local'][site],q['unc'][site]
    b,eta,d,p=models['core']['power']
    _,n=moments(history,b)
    assert len(n)==7
    return q['common'],(d**2+p**2*np.mean(1/n))/7

def guard(pp):
    # Pairs in the two steady components retain their conditional ratio.
    r,s=pp['Prior'],pp['Support']
    def move(a,v):
        pair=v[[0,2]]
        ratio=pair/pair.sum() if pair.sum()>0 else np.array([.5,.5])
        return np.array([(1-a)*ratio[0],a,(1-a)*ratio[1]])
    head=np.sqrt(max(0.,r[1])*max(0.,s[1]))
    tail=np.sqrt(max(0.,1-r[1])*max(0.,1-s[1]))
    w=head/(head+tail) if head+tail>0 else (r[1]+s[1])*.5
    pp.update(Guard=move(w,s),Shape=move(r[1],s),Mass=move(s[1],r))

def solve(m,site,s,info,posteriors,degree,variance,lognormal=False):
    """Invert the monotone response, integrate independent noises, then mix."""
    i = np.flatnonzero(s['e']>0)
    e = s['e'][i,None,None]
    temp,day,point,w = sixth.RULES[degree]
    coeff,eta,daily_sd,point_sd = m['power']
    l = 1-m['irr'][2]
    span = m['bounds'][1]-m['bounds'][0]
    temp0 = info['loc'][None,:,None]+info['harmonic'][i,None,None]+info['t_sd']*temp
    var = np.asarray(variance).reshape(1,-1,1)
    if lognormal:
        v = np.log1p(var)
        multiplier = np.exp(np.sqrt(v)*day-.5*v)
    else:
        multiplier = 1+np.sqrt(var)*day
    gain = eta[site]*e*multiplier*(1+point_sd*point)
    a = 1-coeff[0]*(temp0-25)-coeff[1]*e
    b = coeff[0]*span+coeff[1]*l*e
    slope = l*a-b
    curve = l*b
    assert np.min(slope)>0 and np.min(curve)>=0 and np.min(gain)>0
    shift = info['offset'][i,None,None]*sixth.EYE[0][None,:,None]
    mu = info['mu'][i,:,None]
    sd = m['scale'][None,:,None]
    def cdf(x):
        r = np.clip(a-(x[:,None,None]-shift)/gain,0,slope+curve)
        c = (2*r/(slope+np.sqrt(slope*slope+4*curve*r))).clip(0,1)
        return ndtr((mu-logit(c))/sd)@w
    result = {}
    for key,prob in posteriors.items():
        low,high = np.zeros(len(i)),np.ones(len(i))
        for _ in range(32):
            mid = .5*(low+high)
            below = cdf(mid)@prob < .5
            low = np.where(below,mid,low)
            high = np.where(below,high,mid)
        pred = np.zeros(96)
        pred[i] = .5*(low+high)
        result[key]=pred
    return result



def evaluate(models,history,forecast,*,requested=None,audit=False):
    baseline,old,meta=third.evaluate(models,history,forecast)
    site=forecast.site.iloc[0]
    m=models['core']
    if site not in models['sites']:
        m=third.transfer_core(m,history,forecast)
    assert m['strong']==1
    s=causal.latent_day(m,history,forecast)
    s['T']=forecast.nwp_temp.to_numpy()
    pp,trace=sixth.probabilities(models,m,site,s,old)
    low=bool(pp['Base'].max()<sixth.CUT)
    n,w=eighth.support_probability(models,m,s,site,pp)
    guard(pp)
    var,unc=variance(models,site,history)
    v=var+unc
    meta.update(low=low,n_support=n,weight=w,unc=unc)
    cap=forecast.capacity_mw.to_numpy()
    info=sixth.action_inputs(models,m,site,s)
    trace.update(info)
    trace.update(var=var,adjusted=v)
    if requested:
        prob=pp['Guard'] if low and requested in ('Guard','Joint') else pp['P']
        if requested=='Guard':
            return sixth.solve(m,site,s,info,{'a':prob},5)['a']*cap
        assert requested in ('Gain','Joint')
        return solve(m,site,s,info,{'a':prob},5,v)['a']*cap
    result={k:baseline[k] for k in ('GLS','Combo','VP')}
    pure={'AllM':pp['P']}
    scaled={'Gain':pp['P']}
    if low:
        pure.update({k:pp[k] for k in ('Support','Prior','Guard','Shape','Mass')})
        scaled.update(Joint=pp['Guard'],GainS=pp['Support'])
    def merge(dst,values):
        dst.update({k:v*cap for k,v in values.items()})
    merge(result,sixth.solve(m,site,s,info,pure,5))
    merge(result,solve(m,site,s,info,scaled,5,v))
    merge(result,solve(m,site,s,info,{'Var':pp['P']},5,var))
    merge(result,solve(m,site,s,info,{'LogDay':pp['P']},5,m['power'][2]**2,True))
    merge(result,eighth.integrate(m,site,s,info,{'NoDay':pp['P']},5))
    if not low:
        for k in ('Support','Prior','Guard','Shape','Mass'):result[k]=result['AllM']
        for k in ('Joint','GainS'):result[k]=result['Gain']
    fine={}
    if audit is True or (audit=='low' and low):
        merge(fine,sixth.solve(m,site,s,info,{'Guard':pp['Guard' if low else 'P']},7))
        weights={'Gain':pp['P']}
        if low:weights['Joint']=pp['Guard']
        merge(fine,solve(m,site,s,info,weights,7,v))
        if not low:fine['Joint']=fine['Gain']
    return result,pp,meta,trace,fine

@threadpool_limits.wrap(limits=1)
def action(models,history,forecast,key):
    return evaluate(models,history,forecast,requested=key)
