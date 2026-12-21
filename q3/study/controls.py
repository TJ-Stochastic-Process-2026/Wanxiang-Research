"""Predeclared counterfactuals. These methods are never eligible for recommendation."""
import numpy as np
from scipy.spatial import cKDTree
import match
import solar

OMIT = {"C_match0": (6,7,8), "C_no_clear": (6,), "C_no_change": (7,), "C_no_swing": (8,)}


def fit(train, reference):
    # Keep the exact point labels, training dates, bandwidth rule and power curve.
    coords = reference[1].data
    indexes = {name:cKDTree(np.delete(coords, columns, axis=1)) for name,columns in OMIT.items()}
    return indexes, solar.fit(train)


def predict(bundle, reference, history, forecast):
    indexes, old = bundle
    beta, original, y = reference
    env, x = match._coordinates(forecast, history.iloc[-96:])
    nwp = forecast.nwp_ghi.to_numpy()
    temperature = forecast.nwp_temp.to_numpy()
    coeff = beta[forecast.site.iloc[0]]
    cap = forecast.capacity_mw.to_numpy()
    out = {}

    def power(g):
        return np.clip(match._basis(g, temperature) @ coeff, 0, 1)*cap

    for name, tree in {**indexes, "C_free_zero":original}.items():
        query = np.delete(x[0], OMIT[name], axis=1) if name in OMIT else x[0]
        d, ix = tree.query(query, k=min(tree.n,320))
        w = np.exp(-.5*(d/np.maximum(.62*d[:,[-1]], .35))**2)
        level = env[0]*solar._weighted_median(y[ix], w)
        adjusted = np.maximum(0, nwp+np.minimum(1,env[0]/100)*(level-nwp))
        out[name] = power(adjusted if name=="C_free_zero" else np.where(nwp>0,adjusted,0))
    out["A_phys"] = power(nwp)
    out["C_median"] = power(solar.calibration(old,history,forecast)["C_median"])
    return out
