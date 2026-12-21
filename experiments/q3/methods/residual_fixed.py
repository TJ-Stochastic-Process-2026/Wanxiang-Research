"""18 legacy residual corrections. Training and target feature rows are passed separately."""
import numpy as np
from scipy.special import expit
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics.pairwise import rbf_kernel
from estimate import matrix, forecast, SITES

TIME=np.arange(96)/4
DYNAMIC=['nwp_ghi','nwp_temp','lmd_ghi','lmd_temp','power_mw']


def feature(core,h,f,s):
    day=f.time.iloc[0].dayofyear
    site=SITES.index(f.site.iloc[0])
    N,T=(f[k].to_numpy() for k in DYNAMIC[:2])
    raw=np.stack([matrix(h,k) for k in DYNAMIC],axis=1)
    raw[:,4]/=matrix(h,'capacity_mw')
    q,_,_,_,W,_=forecast(h,core)
    G,L,P=raw[:,2],raw[:,3],raw[:,4]
    stat=np.c_[s['a'],q,np.nanmean(s['v'],1)-W.mean(1),(G-raw[:,0]).mean(1),
               (L-raw[:,1]).mean(1),P.mean(1),P.std(1),G.max(1),raw[:,0].max(1)][::-1]
    lag=raw[::-1].reshape(35,96).copy()
    history=np.r_[s['state'],stat.ravel(),stat.mean(0),stat.std(0)]
    w=s['w']
    env=s['e']*1000
    fc=np.r_[s['q'],w.std(),w.min(),w.max(),w[0],w[-1],w[32:64].mean(),abs(np.diff(w)).mean(),
             s['prob'],s['prob'].max(),N.sum()/env.sum(),
             N.sum()/(env*(1-(core['bounds'][1]-core['bounds'][0])/core['bounds'][1]*expit(w))).sum()]
    meta=np.r_[np.eye(3)[site],np.cos(s['angle']),np.sin(s['angle']),day,np.eye(7)[(day-1)%7]]
    return dict(day=day,site=site,end=core['cutoff'],lag=lag,N=N,T=T,w=w,latent=s['latent'],
                e=s['e'],fc=fc,meta=meta,history=history,b=s['base'],t=s['temperature'])


def stack(rows):
    return {k:np.array([row[k] for row in rows]) for k in rows[0]}


def features(a):
    lag=a['lag'].reshape(len(a['b']),-1)
    blocks={'meta':a['meta'],'forecast':np.c_[a['N'],a['T'],a['w'],a['fc']],
            'past':np.c_[lag,a['history']],'summary':np.c_[a['meta'],a['fc'],a['history']]}
    blocks['all']=np.c_[blocks['meta'],blocks['forecast'],blocks['past']]
    return blocks


def aligned(a):
    F=a['w']
    return np.stack([a['N'],a['T'],F,a['latent'],a['e'],a['b'],a['t']-a['b'],
                     F-uniform_filter1d(F,9,axis=1),np.gradient(F,axis=1)],1)


def basis(a):
    phase=(TIME-12)/5
    return a['e'][:,:,None]*np.stack([np.ones(96),phase,phase**2],-1)


def scale(train,test):
    mean=train.mean(0)
    sd=np.maximum(train.std(0),1e-7)
    return np.clip((train-mean)/sd,-5,5),np.clip((test-mean)/sd,-5,5)


def corrections(train,test,resid):
    end=int(test['end'][0])
    assert np.all(test['end']==end) and train['day'].max()==end<test['day'].min()
    assert np.all(train['day']>train['end'])
    assert all(np.isfinite(v).all() for d in [train,test] for v in d.values())
    assert len(set(zip(train['site'],train['day'])))==len(train['b'])==3*(end-60)
    assert len(set(zip(test['site'],test['day'])))==len(test['b'])
    B=basis(train)
    tr=B.transpose(0,2,1)
    target=np.linalg.solve(tr@B+.03*np.eye(3),tr@resid[:,:,None])[:,:,0].clip(-.45,.45)
    phi=basis(test)
    out={}
    def write(name,change):
        assert name not in out and change.shape==test['b'].shape
        # Only one write per key per fold, always from the untouched base.
        out[name]=np.clip(test['b']+.35*change,0,1)
    other=features(test)
    for k,M in features(train).items():
        a,b=scale(M,other[k])
        n=a.shape[1]
        w=np.linalg.solve(a@a.T/n+8*np.eye(len(a)),target)
        adj=((b@a.T)/n)@w
        write(k+'_linear',np.einsum('ntk,nk->nt',phi,adj))
        tree=ExtraTreesRegressor(n_estimators=100,min_samples_leaf=18,max_features=min(n,50),random_state=179,n_jobs=1)
        adj=tree.fit(a,target).predict(b)
        write(k+'_tree',np.einsum('ntk,nk->nt',phi,adj))
        K=lambda x,y:rbf_kernel(x,y,gamma=.5/n)
        adj=K(b,a)@np.linalg.solve(K(a,a)+4*np.eye(len(a)),target)
        write(k+'_rbf',np.einsum('ntk,nk->nt',phi,adj))
    def view(a,name):
        data={'lags':a['lag'],'curve':aligned(a)}
        z=np.concatenate(list(data.values()),axis=1) if name=='full' else data[name]
        extra=np.c_[a['meta'],a['fc']]
        return np.concatenate([z.transpose(0,2,1),np.broadcast_to(extra[:,None],(*a['e'].shape,extra.shape[1]))],2)
    mask=train['e']>.03
    active=test['e']>0
    for k in ('curve','lags','full'):
        reg=HistGradientBoostingRegressor(loss='absolute_error',max_iter=45,learning_rate=.04,
              max_leaf_nodes=6,min_samples_leaf=150,early_stopping=False,random_state=179)
        reg.fit(view(train,k)[mask],resid[mask]/train['e'][mask],sample_weight=train['e'][mask])
        z=np.zeros_like(test['b'])
        z[active]=test['e'][active]*reg.predict(view(test,k)[active])
        write(k,z)
    assert len(out)==18
    return out


def scan_inputs(a):
    n=len(a['b'])
    x=np.c_[a['meta'],a['fc'],a['history'],a['N'],a['T'],a['w'],a['lag'].reshape(n,-1)]
    matched=np.concatenate([a['lag'],np.stack([a[k] for k in ('N','T','w','latent','e')],1)],1)
    return x,matched


def normalize_scan(a,b):
    # No truth in this function. Means and scales are estimated on historical OOF features.
    def normalize(x,y):return (y-x.mean(0))/np.maximum(x.std(0),1e-8)
    x,u=[normalize(x,y) for x,y in zip(scan_inputs(a),scan_inputs(b))]
    assert np.isfinite(x).all() and np.isfinite(u).all()
    return dict(x=x,u=u,active=b['fc'][:,10:13].argmax(1),history_len=b['history'].shape[1])
