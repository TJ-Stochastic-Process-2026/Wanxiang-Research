"""Station-day forecasting using forecast-day covariates and permitted history only."""
import numpy as np
from threadpoolctl import threadpool_limits
import causal,third,estimate
import day_kernel,day_bias


@threadpool_limits.wrap(limits=1)
def fit(train):
    train=train.sort_values(['site','time']).reset_index(drop=True)
    model=third.fit(train)
    core=model['core']
    x,diag=estimate.observed(train,core)
    strong=estimate.classify(core,diag)==core['strong']
    w=estimate.forecast(train,core)[4]
    model['joint4']=day_kernel.fit(x[strong],w[strong])
    model['bias4']=day_bias.fit(train,model)
    return model


def evaluate(model,h,f,only=False):
    site=f.site.iloc[0]
    m=model['core']
    if site not in model['sites']:m=third.transfer_core(m,h,f)
    k=m['strong']
    s=causal.latent_day(m,h,f)
    s['T']=f.nwp_temp.to_numpy()
    pp=third.probabilities(model,m,site,s)
    eta=m['power'][1][site]
    cap=f.capacity_mw.to_numpy()
    mean,sd,beta,_=model['combo']
    z=np.clip((s['spread']-mean)/sd,-3,3)
    extra=.5*beta*pp['Base'][0]*z*s['e']
    combo=day_bias.base(s,model['combo'])
    base=s['mu'][:,k]
    j=model['joint4']
    center_x,center_w=j['centers']
    dw=s['w']-center_w
    mu=center_x+dw@j['K']['mapping']
    diff=mu-base
    def convert(path,scale):
        cov=m['scale'].copy()
        if np.ndim(scale)==0:
            cov[k]=scale
        else:
            cov=np.broadcast_to(cov,(96,3)).copy()
            cov[:,k]=scale
        means=s['mu'].copy()
        means[:,k]=path
        power=third.convert({**m,'scale':cov},s,pp['Base'],means,eta)
        return np.clip(power+extra,0,1)
    K=convert(mu,j['K']['scale'])
    if only:return K*cap
    no=center_x+dw@j['NoD']['mapping']
    gain=model['vol']['gain']
    vp_mu=s['mu'].copy()
    vp_mu[:,k]=estimate.gls_x(s['w'][None,:],m['ar_rho'])[0]@gain
    local=model['slopes'].get(site,(0,beta))[1]
    t=third.convert(m,s,pp['P'],vp_mu,eta)
    pred=dict(GLS=s['base'],Combo=combo,VP=np.clip(t+.5*local*pp['P'][0]*z*s['e'],0,1),
              L=convert(base+diff.mean(),m['scale'][k]),R=convert(mu-diff.mean(),m['scale'][k]),
              LR=convert(mu,m['scale'][k]),K=K,NoD=convert(no,j['NoD']['scale']))
    x=day_bias.inputs(m,h,s)
    power_adjust={}
    for name,reg in model['bias4']['reg'].items():
        shift=.5*pp['Base'][k]*day_bias.amplitude(reg,x)
        power_adjust['shift_'+name]=shift
        pred[name]=np.clip(combo+shift*s['e'],0,1)
        if name=='B':pred['KB']=np.clip(K+shift*s['e'],0,1)
    features=dict(noon=m['geometry'][estimate.SITES.index(site)],eta=eta,strong=k,yesterday=int(s['state'][-1]),
                  spread=s['spread'],training_days=m['cutoff'],level_change=diff.mean(),
                  offset=dw@j['K']['offset_weight'],offset_sd=j['K']['offset_sd'],**power_adjust,**dict(zip(day_bias.FEATURES,x)))
    paths=dict(base=base,joint=mu,nod=no,w=s['w'],envelope=s['e'],scale=j['K']['scale'],nod_scale=j['NoD']['scale'])
    return {name:y*cap for name,y in pred.items()},pp,features,paths


@threadpool_limits.wrap(limits=1)
def predict(models,history,forecast):
    return evaluate(models,history,forecast,only=True)
