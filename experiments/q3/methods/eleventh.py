"""Frozen shared-error calibration of Support and Guard."""
import numpy as np
from threadpoolctl import threadpool_limits
import estimate, third, sixth, tenth


def solar(m, site, d):
    p = m['geometry']
    length = p[3] + p[4]*np.cos(2*np.pi*(d-p[5])/365)
    return np.clip(2*(estimate.HOUR-p[estimate.SITES.index(site)])/length, -1, 1)


def basis(u):
    return np.stack((np.maximum(-u, 0), 1-abs(u), np.maximum(u, 0)), -1)


@threadpool_limits.wrap(limits=1)
def fit(train):
    """All features and both endpoint predictions precede use of the response."""
    data = train.sort_values(['site', 'time']).reset_index(drop=True)
    model = sixth.fit(data)
    last = model['core']['cutoff']
    bank = []
    for cut, stop in [(60, 90), (90, 181), (181, 273)]:
        if cut >= last:
            break
        prefix = data.loc[data.time.dt.dayofyear <= cut].copy()
        base = sixth.fit(prefix)
        assert base['core']['cutoff'] == cut and base['sites'] == model['sites']
        for site, group in data.groupby('site'):
            for d in range(cut+1, min(stop,last)+1):
                i = 96*(d-1)
                h = group.iloc[i-672:i].reset_index(drop=True)
                f = group.iloc[i:i+96, :5].reset_index(drop=True)
                assert f.time.iloc[0].dayofyear == d and f.time.iloc[0] > prefix.time.max()
                m, s, pp, _, rows, _ = tenth.endpoint(base, h, f)
                center = tenth.mix(rows['Support'], rows['Guard'], .5)
                actual = group.power_mw.iloc[i:i+96].to_numpy()/f.capacity_mw.to_numpy()
                bank.append(dict(site=site, day=d, cut=cut, z=int(pp['Base'].argmax()),
                                 q=s['q'], e=s['e'], u=solar(m,site,d), H=center, Y=actual))
    model['history11'] = bank
    return model


def median(x, w):
    use = w > 0
    if not np.any(use):
        return 0.
    x, w = x[use], w[use]
    order = x.argsort(kind='stable')
    mass = np.cumsum(w[order])
    return float(x[order[np.searchsorted(mass, .5*mass[-1])]])


def shrink(n):
    return n/(60.+n)


def shared(bank, m, site, z, q, u):
    group = [a for a in bank if a['z'] == z]
    n = len(group)
    if n == 0:
        return dict(n_weather=0, n_site=0, mass=0., ess=0., risk=0., global_a=0., bias_a=0.,
                    raw_a=0., analog_a=0.), np.zeros(3), np.zeros(3), np.zeros(96)
    own = np.array([a['site'] == site for a in group])
    e, t, y, h, v = [np.stack([a[key] for a in group]) for key in ('e','q','Y','H','u')]
    residual = np.divide(y-h, e, out=np.zeros_like(y), where=e>0)
    global_a = shrink(n)*median(residual, e)
    bias = global_a+shrink(own.sum())*(median(residual[own], e[own])-global_a)
    L = np.linalg.cholesky(m['forecast_gauss'][z][1])
    distance = np.linalg.solve(L, (t-q).T)
    k = np.exp(-np.sum(distance**2, axis=0)/6.)
    mass = k.sum()
    p = k/k.max() if mass else k
    ess = p.sum()**2/(p@p) if mass else 0.
    risk = 100*(p@abs(y-h).mean(axis=1))/p.sum() if mass else 0.
    w = k[:,None]*e
    raw = median(residual, w)
    analog = shrink(mass)*raw
    sector = w[:,:,None]*basis(v)
    support = (sector.sum(1)/e.sum(1)[:,None]).sum(0)
    local = np.array([median(residual, b) for b in sector.transpose(2,0,1)])
    anchors = analog+shrink(support)*(local-analog)
    profile = basis(u)@anchors
    return dict(n_weather=n, n_site=int(own.sum()), mass=mass, ess=ess, risk=risk,
                global_a=global_a, bias_a=bias, raw_a=raw, analog_a=analog), support, anchors, profile


@threadpool_limits.wrap(limits=1)
def evaluate(model, h, f, requested=None):
    site = f.site.iloc[0]
    cap = f.capacity_mw.to_numpy()
    m, s, pp, tr, rows, meta = tenth.endpoint(model, h, f)
    left, right = rows['Support']*cap, rows['Guard']*cap
    center = tenth.mix(left, right, .5)
    if requested == 'Half':
        return center
    u = solar(m, site, f.time.iloc[0].dayofyear)
    z = int(pp['Base'].argmax())
    stat, support, anchors, profile = shared(model['history11'], m, site, z, s['q'], u)
    adjust = dict(Bias=stat['bias_a'], Analog=stat['analog_a'], Profile=profile,
                  Global=stat['global_a'], Raw=stat['raw_a'], Sfix=stat['analog_a'], Gfix=stat['analog_a'])
    def apply(k):
        origin = left if k=='Sfix' else right if k=='Gfix' else center
        return np.clip(origin+adjust[k]*s['e']*cap, 0., cap)
    if requested:
        return apply(requested)
    baseline, _, old = third.evaluate(model, h, f)
    results = {k:baseline[k] for k in ('VP','GLS','Combo')}
    results.update({k:v*cap for k,v in rows.items()})
    results.update(Half=center)
    results.update({k:apply(k) for k in adjust})
    meta.update(old)
    meta.update(stat)
    meta.update(count=len(model['history11']), move=100*np.mean(abs(right-left)/cap))
    tr.update(solar=u, sector_mass=support, anchors=anchors, profile=profile)
    return results, pp, meta, tr
