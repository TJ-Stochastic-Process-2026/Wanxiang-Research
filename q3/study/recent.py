"""Additional matched retrospective study of memory length in the analog calibrator."""
import numpy as np
from scipy.spatial import cKDTree
from solar import _geometry, _weighted_median, _response, _features

SPECS = {"C_match0":(0,320),"C_match1":(1,320),"C_match7":(7,320),
         "C_narrow":(7,160),"C_broad":(7,640)}


def _trailing(days):
    g = days.lmd_ghi.to_numpy(float).reshape(-1,96)
    t = days.lmd_temp.to_numpy(float).reshape(-1,96).mean(axis=1)
    n = days.nwp_ghi.to_numpy(float).reshape(-1,96)
    envelope,_ = _geometry(n)
    k = g.sum(axis=1)/np.maximum(1,envelope.sum(axis=1))
    variability = abs(np.diff(g,axis=1)).sum(axis=1)/np.maximum(1,g.sum(axis=1))
    return [np.lib.stride_tricks.sliding_window_view(v,7) for v in (k,t,variability)]


def _points(issued,prior):
    n = issued.nwp_ghi.to_numpy(float).reshape(-1,96)
    temp = issued.nwp_temp.to_numpy(float).reshape(-1,96).mean(axis=1)
    env,coords = _geometry(n)
    k,t,v = _trailing(prior)
    previous = np.column_stack([k[:,-1]/.32,(temp-t[:,-1])/7,v[:,-1]/.18])
    past = np.column_stack([k.mean(axis=1)/.32,(temp-t.mean(axis=1))/7])
    def add(x,u):
        return np.concatenate([x,np.repeat(u[:,None,:],96,axis=1)],axis=2)
    one = add(coords,previous)
    return env,{0:coords,1:one,7:add(one,past)}


def fit(train):
    locations,targets,curves = {0:[],1:[],7:[]},[],{}
    for site,data in train.groupby("site"):
        df = data.sort_values("time")
        curves[site] = _response(df.lmd_ghi.to_numpy(),df.lmd_temp.to_numpy(),
                                 (df.power_mw/df.capacity_mw).to_numpy(),"phys")
        # Features of d come only from d-7,...,d-1 and the NWP curve issued for d.
        issued = df.iloc[672:][["nwp_ghi","nwp_temp"]]
        env,coordinates = _points(issued,df.iloc[:-96])
        mask = env>70
        for j in locations:
            locations[j].append(coordinates[j][mask])
        targets.append(df.lmd_ghi.to_numpy()[672:].reshape(-1,96)[mask]/env[mask])
    return curves,{j:cKDTree(np.vstack(z)) for j,z in locations.items()},np.concatenate(targets)


def predict(models,history,forecast):
    curves,trees,values = models
    env,coordinates = _points(forecast,history)
    g,t = forecast.nwp_ghi.to_numpy(),forecast.nwp_temp.to_numpy()
    cap = float(forecast.capacity_mw.iloc[0])
    curve = curves[forecast.site.iloc[0]]
    out = {}
    for key,(j,k) in SPECS.items():
        d,idx = trees[j].query(coordinates[j][0],k=min(trees[j].n,k))
        w = np.exp(-.5*(d/np.maximum(d[:,[-1]]*.62,.35))**2)
        level = env[0]*_weighted_median(values[idx],w)
        ghi = np.where(g>0,np.maximum(0,g+np.minimum(1,env[0]/100)*(level-g)),0)
        out[key] = np.clip(_features(ghi,t,"phys")@curve,0,1)*cap
    return out
