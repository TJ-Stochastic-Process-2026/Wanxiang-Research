"""Phase 4 C_smooth. All eligible training days, no live history coordinates."""
import numpy as np
from scipy.spatial import cKDTree
from solar import _features, _response, _geometry, _weighted_median


def fit(train):
    curves, points, labels = {}, [], []
    for site, data in train.groupby("site"):
        df = data.sort_values("time")
        g = df.lmd_ghi.to_numpy(float)
        curves[site] = _response(g, df.lmd_temp.to_numpy(float),
                                 (df.power_mw/df.capacity_mw).to_numpy(), "phys")
        env, coords = _geometry(df.nwp_ghi.to_numpy(float).reshape(-1, 96))
        ok = env > 70
        points.append(coords[ok])
        labels.append(g.reshape(-1, 96)[ok]/env[ok])
    return curves, cKDTree(np.vstack(points)), np.concatenate(labels)


def predict(models, history, forecast):
    curves, tree, targets = models
    n = forecast.nwp_ghi.to_numpy(float)
    env, coords = _geometry(n[None, :])
    d, ix = tree.query(coords[0], k=min(320, tree.n))
    w = np.exp(-.5*(d/np.maximum(d[:, [-1]]*.62, .35))**2)
    level = env[0]*_weighted_median(targets[ix], w)
    g = np.where(n > 0, np.maximum(0, n+np.minimum(1,env[0]/100)*(level-n)), 0)
    frac = _features(g, forecast.nwp_temp.to_numpy(float), "phys") @ curves[forecast.site.iloc[0]]
    return np.clip(frac, 0, 1)*forecast.capacity_mw.to_numpy()
