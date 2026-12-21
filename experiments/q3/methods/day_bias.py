"""One correction per day, learned from true prefix forecasts on past days."""
import numpy as np
from scipy.optimize import minimize
import causal
from estimate import gls_x
FEATURES=['level','roughness','weighted_level_gap','halfday_diff','temp_anomaly',
          'ghi_error_1','ghi_error_7','temp_error_1','temp_error_7','strong_1']
SELECT={'C':list(range(5)), 'H':list(range(5,10)), 'B':list(range(10))}


def inputs(m,h,s):
    w=s['w']
    level=gls_x(w[None,:],m['ar_rho'])[0,0,1]
    k=m['strong']
    now=[level,np.log(max(s['spread'],1.e-7)),np.average(w,weights=s['e'])-level,
         w[48:].mean()-w[:48].mean(),s['q'][2]-m['thermal'][k]]
    last=[]
    for col in ('ghi','temp'):
        diff=h['nwp_'+col].to_numpy()-h['lmd_'+col].to_numpy()
        last.extend([diff[-96:].mean(),diff.mean()])
    return np.asarray(now+last+[float(s['state'][-1]==k)])


def optimum(y,p,e):
    ok=e>0
    z=(y[ok]-p[ok])/e[ok]
    order=np.argsort(z,kind='stable')
    mass=e[ok][order].cumsum()
    return z[order[np.searchsorted(mass,mass[-1]/2)]]


def base(s,combo):
    mean,sd,slope,n=combo
    return np.clip(s['temperature']+.5*slope*s['prob'][0]*np.clip((s['spread']-mean)/sd,-3,3)*s['e'],0,1)


def records(train,model):
    # At inner cutoff c the sunny correction only uses trace rows already known at c.
    rows=[];meta=[]
    groups=[(site,g.reset_index(drop=True)) for site,g in train.groupby('site')]
    for step in model['nested']:
        m=step['params']
        cut=m['cutoff']
        records=[(x,y) for _,x,y,_,day in model['eligible'] if day<=cut]
        earlier=causal.residual_fit(records)
        n=0
        for site,g in groups:
            for day in range(step['start'],step['stop']+1):
                i=96*(day-1)
                h=g.iloc[i-672:i]
                f=g.iloc[i:i+96,:5]
                assert cut<day<=model['core']['cutoff']
                s=causal.latent_day(m,h,f)
                if np.argmax(s['prob'])!=m['strong']:continue
                p=base(s,earlier)
                x=inputs(m,h,s)
                y=g.power_mw.to_numpy()[i:i+96]/f.capacity_mw.to_numpy()
                rows.append(dict(site=site,day=day,cut=cut,prob=s['prob'][m['strong']],x=x,
                                 amplitude=optimum(y,p,s['e']),bias=(p-y).mean(),mae=abs(p-y).mean()))
                n+=1
        meta.append(dict(cut=cut,end=step['stop'],combo=earlier,selected=n))
    return rows,meta


def objective(w,z,y):
    err=z@w-y
    norm=np.hypot(1.,err)
    return (norm-1).sum()+30*(w@w),z.T@(err/norm)+60*w


def train_one(rows,columns):
    if len(rows)<10:
        return dict(idx=columns,n=len(rows),mean=np.zeros(len(columns)),sd=np.ones(len(columns)),
                    coefficients=np.zeros(len(columns)+1),active=False)
    x=np.array([row['x'] for row in rows])[:,columns]
    y=np.array([row['amplitude'] for row in rows])/.08
    mean=x.mean(0);sd=np.maximum(x.std(0),1.e-8)
    z=np.c_[np.ones(len(y)),np.clip((x-mean)/sd,-3.,3.)]
    est=minimize(objective,np.zeros(z.shape[1]),args=(z,y),jac=True,method='L-BFGS-B',
                 options={'maxiter':400,'ftol':1.e-13,'maxls':80})
    if not est.success:raise RuntimeError(est.message)
    return dict(idx=columns,n=len(rows),mean=mean,sd=sd,coefficients=est.x,active=True,
                value=est.fun,gradient=est.jac)


def fit(train,model):
    rows,meta=records(train,model)
    return dict(rows=rows,meta=meta,reg={name:train_one(rows,cols) for name,cols in SELECT.items()})


def amplitude(reg,x):
    z=np.clip((x[reg['idx']]-reg['mean'])/reg['sd'],-3.,3.)
    return np.clip(.08*(np.r_[1.,z]@reg['coefficients']),-.10,.10)
