"""Day-ahead PV forecast: history-conditioned irradiance analogs and site response.

Only fit() sees the supplied training table. Each predict() starts with an
independent 7-day history and the 96 issued forecasts in local time.
"""
import numpy as np
from scipy.spatial import cKDTree


def _basis(ghi, temp):
    x = ghi / 1000.
    return np.column_stack([x, x*x, x*(temp-20)/20])


def _station_response(df):
    """Robust normalized power response to measured weather in the fit prefix."""
    x = _basis(df.lmd_ghi.to_numpy(), df.lmd_temp.to_numpy())
    y = (df.power_mw / df.capacity_mw).to_numpy()
    w = np.ones(len(y))
    for _ in range(12):
        xt = x.T*w
        beta = np.linalg.solve(xt@x + np.eye(3)*.15, xt@y)
        w = 1 / np.hypot(y - x@beta, .006)
    return beta


def _envelope(nwp):
    # Empirical daylight shape proxy. No observed target-day irradiance is used.
    lit = nwp > 0
    first = lit.argmax(axis=1)
    span = np.maximum(1, 96 - lit[:, ::-1].argmax(axis=1) - first)
    phase = (np.arange(96) - first[:, None] + .5) / span[:, None]
    shape = np.maximum(np.sin(np.pi*np.clip(phase, 0, 1)), 0)**1.2
    return 900*(span[:, None]/56)**1.25 * shape


def _coordinates(issued, yesterday):
    def days(df, name):
        return df[name].to_numpy(dtype=float).reshape(-1, 96)

    n = days(issued, "nwp_ghi")
    env = _envelope(n)
    scale = np.maximum(env, 70)
    level = n.sum(axis=1)/np.maximum(env.sum(axis=1), 1)
    residual = n - level[:, None]*env
    rough = abs(np.diff(n, n=2)).sum(axis=1)/np.maximum(n.sum(axis=1), 1)
    depth = np.sqrt((residual**2).sum(axis=1)/np.maximum((env**2).sum(axis=1), 1))
    local = (residual + np.roll(residual, 1, axis=1) + np.roll(residual, -1, axis=1))/3/scale

    prev = days(yesterday, "lmd_ghi")
    prev_env = _envelope(days(yesterday, "nwp_ghi"))
    clear = prev.sum(axis=1)/np.maximum(1, prev_env.sum(axis=1))
    change = days(issued, "nwp_temp").mean(axis=1) - days(yesterday, "lmd_temp").mean(axis=1)
    swing = abs(np.diff(prev, axis=1)).sum(axis=1)/np.maximum(1, prev.sum(axis=1))
    features = np.broadcast_arrays(level[:, None]/.105, rough[:, None]/.038, depth[:, None]/.08,
                                  n/scale/.15, local/.10, env/470, clear[:, None]/.32,
                                  change[:, None]/7, swing[:, None]/.18)
    return env, np.stack(features, axis=-1)


def fit(train):
    """Use all training sites for analogs, retaining separate physical coefficients."""
    responses, coords, labels = {}, [], []
    for site, data in train.groupby("site"):
        df = data.sort_values("time")
        responses[site] = _station_response(df)
        # Use only dates with a complete 7-day history. The last day is the
        # retained history feature. Target-day measurements are labels only.
        issued = df.iloc[672:][["nwp_ghi", "nwp_temp"]]
        env, x = _coordinates(issued, df.iloc[576:-96])
        mask = env > 70
        coords.append(x[mask])
        observed = df.lmd_ghi.to_numpy()[672:].reshape(-1, 96)
        labels.append(observed[mask]/env[mask])
    return responses, cKDTree(np.vstack(coords)), np.concatenate(labels)


def predict(models, history, forecast):
    """One vector in MW, in the input forecast order. Never update the fitted state."""
    responses, tree, labels = models
    env, x = _coordinates(forecast, history.iloc[-96:])
    distances, indices = tree.query(x[0], k=min(320, tree.n))
    bandwidth = np.maximum(distances[:, [-1]]*.62, .35)
    weights = np.exp(-.5*(distances/bandwidth)**2)
    values = labels[indices]
    order = values.argsort(axis=1)
    mass = np.take_along_axis(weights, order, axis=1).cumsum(axis=1)
    middle = (mass >= mass[:, [-1]]*.5).argmax(axis=1)
    ratio = np.take_along_axis(values, order, axis=1)[np.arange(96), middle]
    nwp = forecast.nwp_ghi.to_numpy()
    blend = np.minimum(1, env[0]/100)
    ghi = np.where(nwp > 0, np.maximum(0, nwp + blend*(env[0]*ratio - nwp)), 0)
    frac = _basis(ghi, forecast.nwp_temp.to_numpy()) @ responses[forecast.site.iloc[0]]
    return np.clip(frac, 0, 1)*forecast.capacity_mw.to_numpy()
