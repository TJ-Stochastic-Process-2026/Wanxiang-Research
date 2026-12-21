"""Fixed stage-six candidates and three controlled diagnostics. No state between calls."""
import numpy as np
from threadpoolctl import threadpool_limits
import causal
import third
import sixth
from sixth import fit


def evaluate(models, history, forecast, *, numerical=False, requested=None):
    baseline, old, meta = third.evaluate(models,history,forecast)
    pred = {k: baseline[k] for k in ('VP','Combo','GLS')}
    site = forecast.site.iloc[0]
    m = models['core']
    if site not in models['sites']:
        m = third.transfer_core(m,history,forecast)
    s = causal.latent_day(m,history,forecast)
    s['T'] = forecast.nwp_temp.to_numpy()
    pp, trace = sixth.probabilities(models,m,site,s,old)
    low = bool(pp['Base'].max() < sixth.CUT)
    meta['low'] = low
    if requested and not low:
        return baseline['VP'].copy()
    cap = forecast.capacity_mw.to_numpy()
    info = sixth.action_inputs(models,m,site,s)
    trace.update(info)
    probs = {'M':pp['P'],'Soft':pp['Soft'],'Level':pp['Level']}
    if requested:
        q = {requested:probs[requested]}
        return sixth.solve(m,site,s,info,q,5)[requested]*cap
    weights = probs.copy() if low else {'M':pp['P']}
    if low:
        weights.update({'Z'+str(i):sixth.EYE[i] for i in range(3)})
    med = sixth.solve(m,site,s,info,weights,5)
    pred['AllM'] = med['M']*cap
    extra = {}
    for name,prob in probs.items():
        pred[name] = med[name]*cap if low else pred['VP'].copy()
        if name == 'M':continue
        if low:
            latent = third.convert(m,s,prob,info['mu'],meta['eta'])
            pred[name+'V'] = np.clip(latent+prob[0]*info['offset'],0,1)*cap
        else:
            pred[name+'V'] = pred['VP'].copy()
    if low:
        extra['state_mw'] = np.stack([med['Z'+str(i)]*cap for i in range(3)])
        if numerical:
            hi = sixth.solve(m,site,s,info,probs,7)
            extra.update({'hi_'+k:v*cap for k,v in hi.items()})
    return pred,pp,meta,trace,extra


@threadpool_limits.wrap(limits=1)
def action(models,history,forecast,key):
    return evaluate(models,history,forecast,requested=key)
