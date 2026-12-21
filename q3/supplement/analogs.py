"""Controlled changes to the frozen analog predictor. The original is called separately."""
import numpy as np
from scipy.spatial import cKDTree
import solar

SCALES = np.array([.105, .038, .08, .15, .10, 470.])
AXES = ("level", "rough", "depth", "point", "local", "height")


def geometry(n, *, peak=900, span_power=1.25, sine_power=1.2, denom=70):
    lit = n > 0
    first = lit.argmax(1)
    span = np.maximum(1, 96-lit[:, ::-1].argmax(1)-first)
    u = (np.arange(96)-first[:, None]+.5)/span[:, None]
    h = peak*(span[:, None]/56)**span_power*np.maximum(np.sin(np.pi*np.clip(u, 0, 1)), 0)**sine_power
    level = n.sum(1)/np.maximum(h.sum(1), 1)
    residual = n-level[:, None]*h
    rough = abs(np.diff(n, n=2)).sum(1)/np.maximum(n.sum(1), 1)
    depth = np.sqrt((residual**2).sum(1)/np.maximum((h**2).sum(1), 1))
    local = (residual+np.roll(residual, 1, 1)+np.roll(residual, -1, 1))/3
    floor = np.maximum(h, denom)
    raw = np.stack(np.broadcast_arrays(level[:, None], rough[:, None], depth[:, None],
                                       n/floor, local/floor, h), axis=-1)
    return h, raw/SCALES


def features(g, t, cols):
    return solar._features(g, t, "phys")[:, cols]


def response(df, cols=(0, 1, 2), eps=.006, ridge=.15, iterations=12):
    x = features(df.lmd_ghi.to_numpy(), df.lmd_temp.to_numpy(), cols)
    y = (df.power_mw/df.capacity_mw).to_numpy()
    w = np.ones(len(x))
    for _ in range(iterations):
        xt = x.T*w
        beta = np.linalg.solve(xt@x+ridge*np.eye(len(cols)), xt@y)
        w = 1/np.hypot(y-x@beta, eps)
    return cols, beta


def perturb(plan):
    for key, pair in plan["sensitivity"].items():
        for tag, value in zip(("lo", "hi"), pair):
            yield "sens_"+key+"_"+tag, key, value


def bank(frames, options, mask=70):
    xy, targets, group, start = [], [], [], 0
    for df in frames:
        f = df.nwp_ghi.to_numpy().reshape(-1, 96)
        g = df.lmd_ghi.to_numpy().reshape(-1, 96)
        h, x = geometry(f, **options)
        ok = h > mask
        xy.append(x[ok])
        targets.append(g[ok]/h[ok])
        group.append(start+np.nonzero(ok)[0])
        start += len(f)
    return cKDTree(np.vstack(xy)), np.concatenate(targets), np.concatenate(group)


def fit(train, plan, full):
    bysite = {s:df.sort_values("time") for s, df in train.groupby("site")}
    pool = list(bysite.values())
    tree, label, day = bank(pool, {})
    curves = {s:response(df) for s, df in bysite.items()}
    libraries, alt, local = {}, {}, {}
    if full:
        local = {s:bank([df], {})[:2] for s, df in bysite.items()}
        for name, key, val in perturb(plan):
            if key in ("peak", "span_power", "sine_power", "denom", "mask"):
                options = {} if key=="mask" else {key:val}
                libraries[name] = (options, slice(None), 1, *bank(pool, options, val if key=="mask" else 70)[:2])
            elif key.startswith("scale"):
                rel = np.ones(6)
                rel[int(key[-1])] = val
                libraries[name] = ({}, slice(None), rel, cKDTree(tree.data/rel), label)
            elif key in ("eps", "ridge", "iterations"):
                alt[name] = {s:response(df, **{key:val}) for s, df in bysite.items()}
        for axis in ("global", *AXES):
            cols = np.arange(3,6) if axis=="global" else np.delete(np.arange(6), AXES.index(axis))
            libraries["ab_drop_"+axis] = ({}, cols, 1, cKDTree(tree.data[:, cols]), label)
        for key, change in [("no_temp",dict(cols=(0,1))), ("no_quadratic",dict(cols=(0,2))),
                            ("least_squares",dict(iterations=1))]:
            alt["ab_"+key] = {s:response(df, **change) for s, df in bysite.items()}
        shared = response(train)
        alt["ab_pooled_response"] = {s:shared for s in bysite}
    return (tree, label, day), curves, libraries, alt, local


def query(tree, x, k=320):
    return tree.query(x, k=min(k, tree.n))


def kernel(dist, band=.62, lower=.35):
    radius = np.maximum(dist[:, [-1]]*band, lower)
    return np.exp(-.5*(dist/radius)**2), radius


def local_linear(dx, targets, weight):
    """Four weighted solves with ridge on slopes only. All 96 systems are independent."""
    x = np.concatenate([np.ones((*dx.shape[:2],1)), dx], axis=-1)
    reg = np.diag([0.]+[.05]*dx.shape[-1])
    w = weight
    for _ in range(4):
        xt = (x*(w/w.sum(1, keepdims=True))[:, :, None]).transpose(0,2,1)
        beta = np.linalg.solve(xt@x+reg, xt@targets[..., None])
        w = weight/np.hypot(targets-(x@beta)[:,:,0], .05)
    return beta[:,0,0]


def predict(bundle, forecast, plan, full):
    (tree, labels, groups), curves, variants, alt, local = bundle
    site = forecast.site.iloc[0]
    f, temp, cap = (forecast[k].to_numpy() for k in ("nwp_ghi","nwp_temp","capacity_mw"))
    h, x = geometry(f[None, :])
    h, x = h[0], x[0]
    dist, ix = query(tree, x)
    w, radius = kernel(dist)
    y = labels[ix]

    def power(g, curve=curves[site]):
        cols, beta = curve
        return np.clip(features(g, temp, cols)@beta, 0, 1)*cap

    def calibrate(ratio, env=h, trust=100):
        alpha = np.minimum(1, env/trust) if trust else 1.
        return np.where(f>0, np.maximum(0, f+alpha*(env*ratio-f)), 0)

    med = solar._weighted_median
    ratio = med(y, w)
    g = calibrate(ratio)
    out = {"replica":power(g)}
    group = groups[ix]
    # Compute station-day weight mass separately for each target slot.
    keys = group+np.arange(96)[:,None]*(groups.max()+1)
    mass = np.bincount(keys.ravel(), weights=w.ravel())[keys]
    adjusted = w/np.sqrt(np.maximum(mass, 1e-300))
    out["C_day"] = power(calibrate(med(y, adjusted)))
    dx = (tree.data[ix]-x[:,None,:])/radius[:,:,None]
    out["C_linear"] = power(calibrate(local_linear(dx, y, w)))
    if not full:
        return out

    for k in plan["grid"]["k"]:
        d, idx = (dist, ix) if k==320 else query(tree, x, k)
        for band in plan["grid"]["bandwidth"]:
            if (k,band)==(320,.62):
                continue
            weights, _ = kernel(d, band)
            out[f"grid_{k}_{round(band*100)}"] = power(calibrate(med(labels[idx], weights)))
    for name, key, value in perturb(plan):
        if key=="floor":
            out[name] = power(calibrate(med(y, kernel(dist, lower=value)[0])))
        if key=="trust":
            out[name] = power(calibrate(ratio, trust=value))
    for name, (options, cols, scale, lib, target) in variants.items():
        env, coords = geometry(f[None,:], **options) if options else (h[None,:], x[None,:,:])
        d, idx = query(lib, coords[0][:,cols]/scale)
        out[name] = power(calibrate(med(target[idx], kernel(d)[0]), env[0]))
    lib, target = local[site]
    d, idx = query(lib, x)
    out["ab_station_only"] = power(calibrate(med(target[idx], kernel(d)[0])))
    out["ab_raw"] = power(f)
    out["ab_uniform"] = power(calibrate(med(y, np.ones_like(w))))
    out["ab_mean"] = power(calibrate(np.average(y, weights=w, axis=1)))
    out["ab_no_shrink"] = power(calibrate(ratio, trust=None))
    for name, mapping in alt.items():
        out[name] = power(g, mapping[site])
    return out
