"""Route D. Learn capacity-normalized deviations from a common irradiance response.

Only daily forecast curves and the previous seven days enter the feature arrays.
All weights and random starts are local to fit; predict never updates them.
"""
import numpy as np
import lightgbm as lgb


SEEDS = (2026, 3407, 2027)
MAIN = "D_tree"
METHODS = ("D_linear", *(f"D_tree_s{s}" for s in SEEDS), MAIN, "D_nohist",
           "D_notemp", "D_mlp")
TREE = dict(objective="regression_l1", num_leaves=8, max_depth=3, learning_rate=.08,
            min_data_in_leaf=300, feature_fraction=.75, max_bin=63,
            deterministic=True, force_col_wise=True, num_threads=1, verbosity=-1)
ROUNDS = 54
WIDTH, STEPS = 12, 48


def _days(df, name):
    return df[name].to_numpy(dtype=float).reshape(-1, 96)


def _envelope(ghi):
    # Phase and amplitude proxy from the day's *forecast* daylight interval.
    lit = ghi > 0
    start = lit.argmax(1)[:, None]
    stop = 96 - lit[:, ::-1].argmax(1)[:, None]
    span = np.maximum(stop - start, 1)
    phase = (np.arange(96) + .5 - start) / span
    sun = np.sin(np.pi * np.clip(phase, 0, 1)) ** 1.2
    return np.where(lit, sun * span / 60, 0.)


def _features(df, sites):
    # During inference df ends in one 96-point forecast, with no measured values.
    f = _days(df, "nwp_ghi") / 1000
    t = _days(df, "nwp_temp")
    envelope = _envelope(f)
    mass = np.maximum(envelope.sum(1), .01)
    sky = f.sum(1) / mass
    g, temp, e = f[7:], t[7:], envelope[7:]
    scale = np.maximum(e, .04)
    index = g / scale
    mean = sky[7:, None]
    # Centered windows are strictly within the forecast for this one target day.
    local = lambda a: np.lib.stride_tricks.sliding_window_view(
        np.pad(a, ((0, 0), (4, 4))), 9, axis=1).sum(axis=-1)
    smooth = local(g) / np.maximum(local(e), .04)
    scatter = np.sqrt(((index - mean)**2 * e).sum(1) / mass[7:])[:, None]
    base = g * (.88 - .09 * (g - .5))
    thermal = -.0035 * g * (temp - 20)
    features = [g, e, index, smooth, index - smooth, mean, smooth - mean, scatter,
                (mean - .5)**2, np.maximum(.45 - index, 0), np.maximum(index - .75, 0)]
    site = df["site"].iloc[0]
    features.extend(float(site == s) for s in sites)
    weather = [temp, temp.mean(1, keepdims=True)]

    # Each row d aggregates days d-7 through d-1. No same-day observations.
    past = df.iloc[:-96]
    real = _days(past, "lmd_ghi") / 1000
    clearness = real.sum(1) / mass[:-1]
    recent = lambda x: np.lib.stride_tricks.sliding_window_view(x, 7)
    previous = recent(clearness)[:, -1:]
    history = [previous, previous - mean, recent(clearness).mean(1, keepdims=True),
               recent(sky[:-1] - clearness).mean(1, keepdims=True),
               recent(np.abs(np.diff(real, axis=1)).sum(1) /
                      np.maximum(real.sum(1), .01))[:, -1:]]
    anomaly = temp.mean(1) - recent(_days(past, "lmd_temp").mean(1)).mean(1)
    sets = {"full": features + weather + history + [anomaly[:, None]],
            "nohist": features + weather, "notemp": features + history}
    X = {k: np.stack(np.broadcast_arrays(*v), axis=-1).reshape(g.size, -1)
         for k, v in sets.items()}
    return X, (base + thermal).ravel(), base.ravel(), scale.ravel(), (g > 0).ravel()


def _neural(x, y, weights, seed):
    """Small tanh network. Full-batch Adam, weighted smooth absolute loss, fixed steps."""
    rng = np.random.default_rng(seed)
    x = np.column_stack((x, np.ones(len(x)))).astype(np.float32)
    y = y.astype(np.float32)
    w = (weights / weights.sum()).astype(np.float32)
    a = rng.normal(0, .35 / np.sqrt(x.shape[1]), (x.shape[1], WIDTH)).astype(np.float32)
    b = rng.normal(0, .02, WIDTH).astype(np.float32)
    first = [np.zeros_like(a), np.zeros_like(b)]
    second = [np.zeros_like(a), np.zeros_like(b)]
    for step in range(1, STEPS + 1):
        h = np.tanh(x @ a)
        r = h @ b - y
        grad = w * r / np.sqrt(r*r + .01**2)
        da = x.T @ ((grad[:, None]*b) * (1 - h*h))
        db = h.T @ grad
        for i, (p, d) in enumerate(((a, da), (b, db))):
            first[i] = .9 * first[i] + .1 * d
            second[i] = .999 * second[i] + .001 * d*d
            p -= .012 * first[i] / (1 - .9**step) / (np.sqrt(second[i]/(1-.999**step)) + 1e-8)
    return a.astype(float), b.astype(float)


def fit(train):
    sites = sorted(train.site.unique())
    blocks, labels = [], []
    for _, df in train.groupby("site"):
        df = df.sort_values("time")
        blocks.append(_features(df, sites))
        labels.append((df.power_mw / df.capacity_mw).to_numpy()[672:])
    active = np.concatenate([b[4] for b in blocks])
    weight = np.concatenate([b[3] for b in blocks])[active]
    y = np.concatenate(labels)[active]
    models = {"sites": sites}
    for key in ("full", "nohist", "notemp"):
        X = np.vstack([b[0][key] for b in blocks])[active]
        baseline = np.concatenate([b[2 if key == "notemp" else 1] for b in blocks])[active]
        # Weighting cancels the normalization under L1, retaining each point's MW/cap loss.
        target = (y - baseline) / weight
        dataset = lgb.Dataset(X, label=target, weight=weight, params=TREE)
        models[key] = [lgb.train(dict(TREE, seed=s), dataset, num_boost_round=ROUNDS)
                       for s in SEEDS]
        if key == "full":
            center, sd = X.mean(0), np.maximum(X.std(0), .001)
            z = (X - center) / sd
            models["scaler"] = center, sd
            models["neural"] = [_neural(z, target, weight, s) for s in SEEDS]
            z = np.column_stack((z, np.ones(len(z))))
            ridge = .05 * weight.sum() * np.eye(z.shape[1])
            ridge[-1, -1] = 0.
            models["linear"] = np.linalg.solve(z.T @ (weight[:, None]*z) + ridge,
                                                z.T @ (weight*target))
    return models


def predict(models, history, forecast):
    import pandas as pd
    df = pd.concat([history, forecast], ignore_index=True)
    X, base, plain, scale, active = _features(df, models["sites"])
    result = {}
    for key, name in (("full", MAIN), ("nohist", "D_nohist"), ("notemp", "D_notemp")):
        paths = [booster.predict(X[key], num_threads=1) for booster in models[key]]
        if key == "full":
            result.update({f"D_tree_s{s}": p for s,p in zip(SEEDS, paths)})
        result[name] = np.mean(paths, axis=0)
    center, sd = models["scaler"]
    z = np.column_stack(((X["full"] - center) / sd, np.ones(96)))
    result["D_linear"] = z @ models["linear"]
    result["D_mlp"] = np.mean([np.tanh(z @ a) @ b for a,b in models["neural"]], axis=0)
    cap = forecast.capacity_mw.to_numpy()
    return {m: cap * np.where(active, (plain if m=="D_notemp" else base) + scale*result[m], 0)
            for m in METHODS}


def diagnostics(models):
    return dict(sites=list(models["sites"]), seeds=list(SEEDS), lightgbm=TREE,
                rounds=ROUNDS, mlp_width=WIDTH, mlp_steps=STEPS, ridge_scaled_alpha=.05)
