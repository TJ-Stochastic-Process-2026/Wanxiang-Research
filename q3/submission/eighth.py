"""Power-space posterior actions with observed transition support.

The ablation solver specializes sixth.solve by integrating only active axes.
The production actions use sixth.solve itself, never the ablation code.
"""
import numpy as np
from scipy.special import ndtr, logit
from threadpoolctl import threadpool_limits
import third, sixth, causal
from sixth import fit, EYE

def rule(mask):
    x,w=np.polynomial.hermite.hermgauss(5)
    axes=[(x*np.sqrt(2),w/np.sqrt(np.pi)) if mask&bit else (np.zeros(1),np.ones(1))
          for bit in (4,2,1)]
    nodes=np.meshgrid(*[a[0] for a in axes],indexing='ij')
    weights=np.meshgrid(*[a[1] for a in axes],indexing='ij')
    return *(z.ravel() for z in nodes),np.prod(weights,axis=0).ravel()

RULES={k:rule(k) for k in range(7)}

def integrate(m,site,s,info,posteriors,degree):
    """Invert the monotone response, integrate independent noises, then mix."""
    i = np.flatnonzero(s['e']>0)
    e = s['e'][i,None,None]
    temp,day,point,w = RULES[degree]
    coeff,eta,daily_sd,point_sd = m['power']
    l = 1-m['irr'][2]
    span = m['bounds'][1]-m['bounds'][0]
    temp0 = info['loc'][None,:,None]+info['harmonic'][i,None,None]+info['t_sd']*temp
    gain = eta[site]*e*(1+daily_sd*day)*(1+point_sd*point)
    a = 1-coeff[0]*(temp0-25)-coeff[1]*e
    b = coeff[0]*span+coeff[1]*l*e
    slope = l*a-b
    curve = l*b
    assert np.min(slope)>0 and np.min(curve)>=0 and np.min(gain)>0
    shift = info['offset'][i,None,None]*EYE[0][None,:,None]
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



def support_probability(models,m,s,site,pp):
    state=m['strong']
    z=s['state']
    if site in models['sites']:
        n=int(round(m['transitions'][site][z[-1]].sum()-1.5))
    else:
        n=int(np.sum(z[:-1]==z[-1]))
    w=n/(n+6.)
    p,l,b=pp['P'],pp['Level'],pp['Base']
    stable=np.arange(3)!=state
    def reassign(total,shape):
        v=shape[stable]
        out=total.copy()
        out[stable]=total[stable].sum()*(v/v.sum() if v.sum()>0 else .5)
        return out
    pp.update(Support=(1-w)*b+w*l,Damp=(1-w)*p+w*l,Prior=(1-w)*b+w*p,
              Pair=reassign(p,l),Mass=reassign(l,p))
    return n,w


def evaluate(models,history,forecast,*,requested=None,audit=False):
    baseline,old,meta=third.evaluate(models,history,forecast)
    site=forecast.site.iloc[0]
    m=models['core']
    if site not in models['sites']:
        m=third.transfer_core(m,history,forecast)
    s=causal.latent_day(m,history,forecast)
    s['T']=forecast.nwp_temp.to_numpy()
    pp,trace=sixth.probabilities(models,m,site,s,old)
    low=bool(pp['Base'].max()<sixth.CUT)
    n,w=support_probability(models,m,s,site,pp)
    meta.update(low=low,n_support=n,weight=w)
    cap=forecast.capacity_mw.to_numpy()
    info=sixth.action_inputs(models,m,site,s)
    trace.update(info)
    if requested:
        if requested=='Level' and not low:
            return baseline['VP'].copy()
        label={'AllM':'P','Level':'Level','Overlay':'Level','Support':'Support'}[requested] if low else 'P'
        return sixth.solve(m,site,s,info,{label:pp[label]},5)[label]*cap
    result={k:baseline[k] for k in ('GLS','Combo','VP')}
    additions=['Level','Support','Prior','Damp','Pair','Mass']
    weights={k:pp[k] for k in (['P']+additions if low else ['P'])}
    med=sixth.solve(m,site,s,info,weights,5)
    result['AllM']=med['P']*cap
    result['M']=result['AllM'] if low else result['VP']
    for key in additions:
        result[key]=med[key]*cap if low else result['AllM']
    result['Overlay']=result['Level']
    if not low:
        result['Level']=result['VP']
    for mask in range(7):
        result['N'+format(mask,'03b')]=integrate(m,site,s,info,{'P':pp['P']},mask)['P']*cap
    extra={}
    if audit is True or (audit=='low' and low):
        needed=['P','Level','Support'] if low else ['P']
        extra={k:v*cap for k,v in sixth.solve(m,site,s,info,{k:pp[k] for k in needed},7).items()}
    return result,pp,meta,trace,extra


@threadpool_limits.wrap(limits=1)
def action(models,history,forecast,key):
    return evaluate(models,history,forecast,requested=key)
