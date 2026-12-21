"""Conditional state inference using only the current prefix and case."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, ndtr, logit
from threadpoolctl import threadpool_limits
import estimate
import causal
import third

CUT = .90
DIM = 96
NEW = ('F', 'M', 'FM', 'PathM', 'Hard', 'Level', 'NoTemp', 'Flat', 'Local', 'Soft')
LOG2PI = np.log(2*np.pi)
EYE = np.eye(3)


def profile(w, rho):
    """Profile the intercept and two variances using stationary AR whitening."""
    days, length = w.shape
    den = (length*(1-rho)+2*rho)/(1+rho)
    level = ((1-rho)*w.sum(1)+rho*(w[:, 0]+w[:, -1]))/((1-rho)*length+2*rho)
    x = w-level[:, None]
    innovation = x[:, 1:]-rho*x[:, :-1]
    shape = (x[:, 0]**2+(innovation**2).sum(1)/(1-rho*rho)).mean()
    level_var = level.var()
    sigma2 = max(shape/(length-1), 1e-10)
    if level_var*den < sigma2:
        sigma2 = max((shape+level_var*den)/length, 1e-10)
    tau2 = max(level_var-sigma2/den, 0.)
    big = sigma2+den*tau2
    logdet = (length-1)*(np.log1p(-rho*rho)+np.log(sigma2))+np.log(big)
    nll = .5*(length*LOG2PI+logdet+shape/sigma2+level_var*den/big)
    return dict(n=days,rho=rho,center=level.mean(),sigma2=sigma2,tau2=tau2,den=den,
                logdet=logdet,nll=nll)


def fit_emission(w):
    assert w.shape[1]==DIM and np.isfinite(w).all() and len(w)>=3
    opt = minimize_scalar(lambda rho:profile(w,rho)['nll'],bounds=(0.,.999),
                          method='bounded',options=dict(xatol=1e-9,maxiter=200))
    if not opt.success:
        raise RuntimeError(opt.message)
    fit = min((profile(w,rho) for rho in (0.,opt.x,.999)),key=lambda p:p['nll'])
    rho = fit['rho']
    gap = np.abs(np.subtract.outer(np.arange(DIM),np.arange(DIM)))
    covariance = fit['tau2']+fit['sigma2']*rho**gap
    fit.update(evaluations=opt.nfev,level_variance=covariance.mean())
    return fit


@threadpool_limits.wrap(limits=1)
def fit(train):
    train = train.sort_values(['site','time']).reset_index(drop=True)
    fitted = third.fit(train)
    core = fitted['core']
    labels = estimate.classify(core, estimate.observed(train, core)[1])
    w = estimate.forecast(train, core)[4]
    fitted['path6'] = [fit_emission(w[labels==k]) for k in range(3)]
    assert [p['n'] for p in fitted['path6']]==list(core['counts'])
    return fitted


def log_emission(w, param):
    x = w-param['center']
    rho = param['rho']
    v = (1-rho*rho)
    y = x[1:]-rho*x[:-1]
    den = param['den']
    b = ((1-rho)*x.sum()+rho*(x[0]+x[-1]))/(1+rho)
    q = (x[0]**2+y@y/v-b*b/den)/param['sigma2']
    q += (b*b/den)/(param['sigma2']+den*param['tau2'])
    a = -.5*(q+param['logdet']+len(x)*LOG2PI)
    level_var = param['level_variance']
    level = -.5*(x.mean()**2/level_var+np.log(level_var)+LOG2PI)
    return a,level


def prior_rows(models, m, site, s):
    trans = m['transitions']
    count = trans[site]
    if site in models['sites']:
        other = sum(p-.5 for k,p in trans.items() if k!=site)+.5
        pooled = count+6*third.normalize(other)
    else:
        z = s['state']
        links = np.bincount(3*z[:-1]+z[1:], minlength=9).reshape(3,3)
        pooled = 6*third.normalize(count)+links
    y = s['state'][-1]
    return third.normalize(pooled)[y],third.normalize(count)[y]


def probabilities(models, m, site, s, original):
    prior,local = prior_rows(models,m,site,s)
    path,level = np.array([log_emission(s['w'],k) for k in models['path6']]).T
    th = m['thermal']
    var = th[6]**2+th[7]**2
    temp = -.5*((s['q'][2]-th[:3])**2/var+np.log(var)+LOG2PI)
    summ = np.array([estimate.logpdf(s['q'],a,b) for a,b in m['forecast_gauss']])
    logp = np.log(prior)
    p = original['P']
    assert np.max(abs(softmax(summ+logp)-p))<1e-11
    new = softmax(path+temp+logp)
    mixed = (new+p)*.5
    pp = dict(Base=original['Base'],P=p,Path=new,F=mixed,
              Level=(p+softmax(level+temp+logp))*.5,
              NoTemp=(p+softmax(path+logp))*.5,
              Local=(original['Base']+softmax(path+temp+np.log(local)))*.5,
              Flat=(softmax(summ)+softmax(path+temp))*.5,
              Soft=softmax((summ+logp)/1.25))
    trace = dict(prior=prior,local=local,path=path,level=level,temp=temp,
                 summary=summ,q=s['q'],w=s['w'],envelope=s['e'])
    return pp,trace


def nodes(degree):
    x,w = np.polynomial.hermite.hermgauss(degree)
    grid = np.array(np.meshgrid(*([x*np.sqrt(2)]*3),indexing='ij')).reshape(3,-1)
    weights = np.prod(np.array(np.meshgrid(*([w/np.sqrt(np.pi)]*3),indexing='ij')),axis=0)
    return *grid,weights.ravel()


RULES = {k:nodes(k) for k in (5,7)}


def action_inputs(models, m, site, s):
    mu = s['mu'].copy()
    mu[:,m['strong']] = estimate.gls_x(s['w'][None,:],m['ar_rho'])[0]@models['vol']['gain']
    avg,sd,beta,_ = models['combo']
    slope = models['slopes'].get(site,(0,beta))[1]
    offset = .5*slope*np.clip((s['spread']-avg)/sd,-3,3)*s['e']
    th = m['thermal']
    weight = th[6]**2/(th[6]**2+th[7]**2)
    loc = th[:3]+th[3]*np.cos(s['angle'])+weight*(s['q'][2]-th[:3])
    t_sd = np.sqrt(th[5]**2+1/(1/th[6]**2+1/th[7]**2))
    geom = m['geometry']
    harmonic = geom[7]*np.cos(2*np.pi*(estimate.HOUR-geom[8])/24)
    return dict(mu=mu,offset=offset,loc=loc,t_sd=np.asarray(t_sd),harmonic=harmonic)


def solve(m,site,s,info,posteriors,degree):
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


def evaluate(models, history, forecast, *, audit=True, numerical=True):
    ref,old,meta = third.evaluate(models,history,forecast)
    preds = {k:ref[k] for k in ('GLS','Combo','VP')}
    site = forecast.site.iloc[0]
    m = models['core']
    if site not in models['sites']:
        m = third.transfer_core(m,history,forecast)
    s = causal.latent_day(m,history,forecast)
    s['T'] = forecast.nwp_temp.to_numpy()
    prob,trace = probabilities(models,m,site,s,old)
    gate = bool(prob['Base'].max()<CUT)
    meta['low'] = gate
    if not gate:
        preds.update({k:ref['VP'].copy() for k in NEW})
        return preds,prob,meta,trace,{}
    cap = forecast.capacity_mw.to_numpy()
    info = action_inputs(models,m,site,s)
    trace.update(info)
    weights = {'FM':prob['F']}
    if audit:
        weights.update(M=prob['P'],PathM=prob['Path'],Level=prob['Level'],NoTemp=prob['NoTemp'],
                       Flat=prob['Flat'],Local=prob['Local'],Soft=prob['Soft'])
        weights.update({'Z'+str(i):EYE[i] for i in range(3)})
    power = solve(m,site,s,info,weights,5)
    extra = {}
    preds['FM'] = power['FM']*cap
    if audit:
        shifted = third.convert(m,s,prob['F'],info['mu'],meta['eta'])+prob['F'][0]*info['offset']
        preds['F'] = np.clip(shifted,0,1)*cap
        for k in weights:
            if not k.startswith('Z'):
                preds[k] = power[k]*cap
        extra['state_mw'] = np.stack([power['Z'+str(k)]*cap for k in range(3)])
        preds['Hard'] = extra['state_mw'][prob['F'].argmax()]
        if numerical:
            extra['degree7'] = solve(m,site,s,info,{'FM':prob['F']},7)['FM']*cap
    return preds,prob,meta,trace,extra


@threadpool_limits.wrap(limits=1)
def predict(models,history,forecast):
    return evaluate(models,history,forecast,audit=False,numerical=False)[0]['FM']
