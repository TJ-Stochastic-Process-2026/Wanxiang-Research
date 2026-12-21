"""Capacity-normalized response and forecast calibration. Inputs at day start only."""
import numpy as np
from scipy.spatial import cKDTree

METHODS = ("A_linear","A_piece","A_temp","A_phys","A_history",
           "C_const","C_mean","C_median","C_local","C_shape","C_smooth","C_context")
EDGES = np.array([50,100,200,300,400,500,600,700,800,900])


def _features(g, t, kind):
    x = g/1000.
    if kind=="linear":
        return x[:,None]
    if kind=="phys":
        return np.column_stack([x,x*x,x*(t-20)/20])
    z = np.column_stack([x,*[np.maximum(x-k,0) for k in (.15,.35,.55,.75)]])
    return np.column_stack([z,x*(t-20)/20]) if kind=="temp" else z


def _response(g,t,y,kind):
    x = _features(g,t,kind)
    # Smooth approximation to absolute loss with ridge stabilization.
    w = np.ones(len(x))
    for _ in range(12):
        xt = x.T*w
        beta = np.linalg.solve(xt@x+np.eye(x.shape[1])*.15,xt@y)
        w = 1/np.hypot(y-x@beta,.006)
    return beta


def _geometry(n):
    # Solar envelope proxy, not an astronomical model. Its timing uses only the issued profile.
    lit = n>0
    first = np.argmax(lit,axis=1)
    span = np.maximum(1,96-np.argmax(lit[:,::-1],axis=1)-first)
    phase = (np.arange(96)-first[:,None]+.5)/span[:,None]
    envelope = 900*(span[:,None]/56)**1.25*np.maximum(np.sin(np.pi*np.clip(phase,0,1)),0)**1.2
    k = n.sum(axis=1)/np.maximum(envelope.sum(axis=1),1)
    dev = n-k[:,None]*envelope
    roughness = abs(np.diff(n,n=2)).sum(axis=1)/np.maximum(n.sum(axis=1),1)
    depth = np.sqrt((dev**2).sum(axis=1)/np.maximum((envelope**2).sum(axis=1),1))
    x = n/np.maximum(envelope,70)
    loc = (dev+np.roll(dev,1,axis=1)+np.roll(dev,-1,axis=1))/3/np.maximum(envelope,70)
    coords = np.stack(np.broadcast_arrays(k[:,None]/.105,roughness[:,None]/.038,depth[:,None]/.08,
                                         x/.15,loc/.10,envelope/470),axis=-1)
    return envelope,coords


def _bin(g):
    return np.searchsorted(EDGES,g,side="right")


def fit(train):
    sites,clouds,errors,indices = {},[],[],[]
    for s,df in train.groupby("site"):
        n,t,g,a = (df[v].to_numpy(dtype=float) for v in ("nwp_ghi","nwp_temp","lmd_ghi","lmd_temp"))
        y = (df.power_mw/df.capacity_mw).to_numpy()
        params = {name:_response(n,t,y,name) for name in ("linear","piece","temp")}
        params["phys"] = _response(g,a,y,"phys")
        bias = g-n
        avg = np.median(bias[n>0])
        table = []
        for j in range(len(EDGES)+1):
            b = bias[(n>0)&(_bin(n)==j)]
            q = len(b)/(len(b)+80)
            table.append(q*np.array([b.mean(),np.median(b)]) if len(b) else np.zeros(2))
        sites[s] = params,avg,np.array(table)
        env,coords = _geometry(n.reshape(-1,96))
        ok = env>70
        clouds.append(coords[ok])
        errors.append(bias.reshape(-1,96)[ok]/env[ok])
        indices.append(g.reshape(-1,96)[ok]/env[ok])
    return sites,cKDTree(np.vstack(clouds)),np.concatenate(errors),np.concatenate(indices)


def diagnostics(models):
    return {s:dict(beta={k:v.tolist() for k,v in params.items()},median_shift=float(avg),bins=bins.tolist())
            for s,(params,avg,bins) in models[0].items()}


def _weighted_median(data,w):
    ix = data.argsort(axis=1)
    mass = np.take_along_axis(w,ix,axis=1).cumsum(axis=1)
    return np.take_along_axis(data,ix,axis=1)[np.arange(len(w)),(mass>=mass[:,[-1]]*.5).argmax(axis=1)]


def calibration(models,history,forecast):
    sites,tree,errors,indices = models
    _,shift,bins = sites[forecast.site.iloc[0]]
    g = forecast.nwp_ghi.to_numpy(float)
    h = history.nwp_ghi.to_numpy(float)
    r = history.lmd_ghi.to_numpy()-h
    local = np.zeros_like(bins[:,1])
    for j in range(len(local)):
        v = r[(h>0)&(_bin(h)==j)]
        if len(v):
            local[j] = len(v)/(len(v)+48)*(np.median(v)-bins[j,1])
    env,coords = _geometry(g[None,:])
    dist,ix = tree.query(coords[0],k=min(320,tree.n))
    w = np.exp(-.5*(dist/np.maximum(dist[:,[-1]]*.62,.35))**2)
    delta = env[0]*_weighted_median(errors[ix],w)
    level = env[0]*_weighted_median(indices[ix],w)
    trust = np.minimum(1,env[0]/100)
    j = _bin(g)
    choices = {"C_const":g+shift,"C_mean":g+bins[j,0],"C_median":g+bins[j,1],
               "C_local":g+bins[j,1]+local[j],"C_shape":g+trust*delta,
               "C_smooth":g+trust*(level-g),"C_context":g+trust*.5*(delta+level-g)}
    return {key:np.where(g>0,np.maximum(values,0),0) for key,values in choices.items()}


def evaluate(models,history,forecast):
    params = models[0][forecast.site.iloc[0]][0]
    cap = float(forecast.capacity_mw.iloc[0])
    g,t = forecast.nwp_ghi.to_numpy(float),forecast.nwp_temp.to_numpy(float)
    result = {"A_"+key:_features(g,t,key)@v for key,v in params.items()}
    actual = history.lmd_ghi.to_numpy(float)
    fitted = _features(actual,history.lmd_temp.to_numpy(float),"phys")@params["phys"]
    valid = fitted>.1
    factor = np.median(history.power_mw.to_numpy()[valid]/cap/fitted[valid]) if valid.any() else 1.
    result["A_history"] = result["A_phys"]*(1+.5*(np.clip(factor,.85,1.15)-1))
    corrected = calibration(models,history,forecast)
    for key,values in corrected.items():
        result[key] = _features(values,t,"phys")@params["phys"]
    return {k:v*cap for k,v in result.items()},corrected


def predict(models,history,forecast):
    return evaluate(models,history,forecast)[0]
