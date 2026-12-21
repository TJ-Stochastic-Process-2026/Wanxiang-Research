"""Frozen posterior integration for pointwise normalized absolute error.

Only fit and predict are entry points for the course driver. No observed
responses are used by the numerical integration for a new case.
"""
import numpy as np
from scipy.special import expit, ndtri
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
import third, causal, estimate, joint, day_kernel

ACTIONS = ('GLS', 'Combo', 'VP')
LEVELS = [.05, .25, .5, .75, .95]


@threadpool_limits.wrap(limits=1)
def fit_train(train, sensitivity):
    train = train.sort_values(['site', 'time']).reset_index(drop=True)
    model = third.fit(train)
    m = model['core']
    values, diag = estimate.observed(train, m)
    labels = estimate.classify(m, diag)
    w = estimate.forecast(train, m)[4]
    kernels = []
    for k in range(3):
        subset = labels == k
        assert subset.sum() == m['counts'][k]
        par, center = joint.fit_joint(values[subset], w[subset])
        gain, sd = estimate.conditional_terms(par)
        assert (sd**2 >= par[3] - 1e-10).all()
        kernels.append((par, center[0], center[-1], gain, sd))
    model['kernel5'] = kernels
    if sensitivity:
        strong = labels == m['strong']
        model['full5'] = day_kernel.fit(values[strong], w[strong])
    return model


def fit(train):
    return fit_train(train, False)


def prepare(model, h, f):
    site = f.site.iloc[0]
    m = model['core']
    if site not in model['sites']:
        m = third.transfer_core(m, h, f)
    s = causal.latent_day(m, h, f)
    ix = np.flatnonzero(s['e'] > 0)
    p = m['geometry']
    th = m['thermal']
    weight = th[6]**2 / (th[6]**2 + th[7]**2)
    temp = th[:3] + th[3]*np.cos(s['angle']) + weight*(s['q'][2] - th[:3])
    thermal_sd = np.sqrt(1/(1/th[6]**2 + 1/th[7]**2) + th[5]**2)
    seeds = [int(np.random.SeedSequence([base, f.time.iloc[0].toordinal(), 'ABC'.index(site)])
                 .generate_state(1)[0]) for base in (1907, 3407, 2027)]
    b, eta, daily, point = m['power']
    ctx = dict(ix=ix, e=s['e'][ix, None], prob=s['prob'], eta=eta[site], b=b,
               daily=daily, point=point, attenuation=1-m['irr'][2],
               harmonic=p[7]*np.cos(2*np.pi*(ix[:, None]/4-p[8])/24),
               loc=temp, thermal_sd=thermal_sd, span=m['bounds'][1]-m['bounds'][0])
    kernels = model['kernel5']
    mus = np.column_stack([a+(s['w']-b)@gain for _,a,b,gain,_ in kernels])
    sigmas = np.column_stack([sd for *_,sd in kernels])
    private = np.array([par[3] for par,*_ in kernels])
    laws = {'J': (mus, sigmas, private)}
    if 'full5' in model:
        day = model['full5']
        a, b = day['centers']
        k = m['strong']
        x, t, d = mus.copy(), sigmas.copy(), private.copy()
        x[:, k] = a+(s['w']-b)@day['K']['mapping']
        t[:, k] = day['K']['scale']
        d[k] = day['params'][3]
        laws['D'] = x, t, d
        laws['R'] = s['mu'], np.broadcast_to(m['scale'], s['mu'].shape), np.zeros(3)
    return ctx, seeds, laws


def sample_inputs(ctx, u):
    state = np.searchsorted(np.cumsum(ctx['prob']), u[:, 0]).clip(0, 2)
    eps = ndtri(u[:, 1:].clip(1e-12, 1-1e-12)).T
    base = ctx['loc'][state]+ctx['thermal_sd']*eps[-3]
    gain = (1+ctx['daily']*eps[-2])*(1+ctx['point']*eps[-1])
    return state, eps[:-3], base[None, :]+ctx['harmonic'], gain


def response(c, cloud, temp, gain):
    t = temp-c['span']*cloud
    g = c['e']*(1-c['attenuation']*cloud)
    b = c['b']
    return np.clip(c['eta']*g*(1-b[0]*(t-25)-b[1]*g)*gain, 0, 1)


def sample(c, law, draws, bound=False):
    mu, sd, d = law
    z, eps, t, gain = draws
    idx = c['ix'][:, None], z[None, :]
    if len(eps) == 1 or not np.any(d):
        latent = mu[idx]+sd[idx]*eps[0]
    else:
        left = sd**2-d
        assert left.min() >= -1e-10
        shared = mu[idx]+np.sqrt(left.clip(0))[idx]*eps[0]
        latent = shared+np.sqrt(d[z])*eps[1]
    y = response(c, expit(latent), t, gain)
    if not bound:
        return y
    oracle = response(c, expit(shared), t, gain)
    b, l, e = c['b'], c['attenuation'], c['e']
    a = 1-b[0]*(t-25)-b[1]*e
    h = b[0]*c['span']+b[1]*e*l
    monotone = (h-l*a)*(h-l*a-2*l*h) >= 0
    lower = (np.abs(y-oracle)*monotone).mean(axis=1)
    return y, lower, (~monotone).sum(axis=1)


def all_day(ix, x):
    out = np.zeros(x.shape[:-1]+(96,), dtype=x.dtype)
    out[..., ix] = x
    return out


def state_medians(c, law, y, z):
    count = np.bincount(z, minlength=3)
    center = response(c, expit(law[0][c['ix']]), c['loc']+c['harmonic'], 1.)
    for k in range(3):
        if count[k]:
            center[:, k] = np.median(y[:, z == k], axis=1)
    return center, count


def integrate(c, law, draws, actions, state=None):
    x, y = draws
    if state is not None:
        first, lower, dropped = sample(c, law, x, True)
    else:
        first = sample(c, law, x)
        dropped = None
    second = sample(c, law, y)
    loss = [.5*(np.abs(first-a[:, None]).mean(1)+np.abs(second-a[:, None]).mean(1))
            for a in actions]
    loss.append(.5*np.abs(first-second).mean(1))
    if state is not None:
        disclosure = .5*(np.abs(first-state[:, x[0]]).mean(1)+np.abs(second-state[:, y[0]]).mean(1))
        loss += [disclosure, lower]
    return np.stack(loss), dropped


def quantile_inputs(c, seed):
    return sample_inputs(c, qmc.Sobol(5, scramble=True, seed=seed).random_base2(13))


@threadpool_limits.wrap(limits=1)
def predict(models, history, forecast):
    c, seeds, laws = prepare(models, history, forecast)
    y = sample(c, laws['J'], quantile_inputs(c, seeds[0]))
    return all_day(c['ix'], np.median(y, axis=1))*forecast.capacity_mw.to_numpy()


def evaluate(model, h, f):
    prior, pp, features = third.evaluate(model, h, f)
    out = {name: prior[name] for name in ACTIONS}
    c, seeds, laws = prepare(model, h, f)
    assert np.array_equal(pp['Base'], c['prob'])
    ix = c['ix']
    cap = f.capacity_mw.to_numpy()
    info = dict(seed=np.array(seeds, dtype=np.uint32), envelope=all_day(ix,c['e'][:,0]),
                loc=c['loc'], thermal_sd=np.array(c['thermal_sd']),
                harmonic=all_day(ix,c['harmonic'][:,0]), eta=np.array(c['eta']))
    q = quantile_inputs(c, seeds[0])
    paired = []
    for seed in seeds[1:]:
        u = qmc.Sobol(11, scramble=True, seed=seed).random_base2(11)
        paired.append((sample_inputs(c,u[:, :6]),sample_inputs(c,u[:, 6:])))
    for name, law in laws.items():
        y = sample(c, law, q)
        quant = np.quantile(y, LEVELS, axis=1)

        quant[2] = np.median(y, axis=1)
        out[name] = all_day(ix, quant[2])*cap
        states = None
        if name == 'J':
            states, counts = state_medians(c, law, y, q[0])
            info['class_medians'] = all_day(ix, states.T)
            info['class_counts'] = counts
            info['half'] = all_day(ix, np.median(y[:, :4096], axis=1))
        actions = [quant[2]]+[out[k][ix]/cap[ix] for k in ACTIONS]
        estimates = [integrate(c,law,p,actions,states) for p in paired]
        info[name+'_loss'] = all_day(ix,np.stack([v for v,_ in estimates]))
        if name == 'J':
            info['nonmonotone'] = all_day(ix,np.stack([v for _,v in estimates]))
        info[name+'_q'] = all_day(ix, quant)
        for k, values in zip(('mu','sd','d'), law):
            info[name+'_'+k] = values
    return out, pp, features, info
