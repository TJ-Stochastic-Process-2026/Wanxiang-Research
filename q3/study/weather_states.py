"""站内天气 HMM，按预测时可见的发射坐标估计辐照校准倍数。"""
import numpy as np
from scipy.special import ndtr

ORDERS = (2, 3, 4)
SEEDS = (2026, 3407, 2027)
MEMORY = {"iid": 0, "day": 1, "week": 7}
METHODS = ["B_null"] + [f"B_{name}{k}" for k in ORDERS for name in MEMORY]


def _response(ghi, temp):
    g = ghi / 1000.
    return np.column_stack((g, g*g, g*(temp-20)/20,
                            np.maximum(g-.25, 0.), np.maximum(g-.60, 0.)))


def _fit_response(data):
    # 仅训练期可见实测辐照和温度。平滑绝对损失降低尖峰对站内物理曲线的影响。
    x = _response(data.lmd_ghi.to_numpy(), data.lmd_temp.to_numpy())
    y = (data.power_mw/data.capacity_mw).to_numpy()
    w = np.ones(len(y))
    for _ in range(8):
        xt = x.T * w
        coef = np.linalg.solve(xt @ x + .05*np.eye(x.shape[1]), xt @ y)
        w = .003 / np.hypot(y-x @ coef, .003)
    return coef


def _rough(g):
    # 与 Phase 3 一致的日间相对总变差，取对数压缩偏态。
    a = g[:, 32:64]
    return np.log(.01 + np.abs(np.diff(a, axis=1)).sum(1) / np.maximum(a.sum(1), 1.))


def _weather(df, *, observed):
    f = df.nwp_ghi.to_numpy().reshape(-1, 96)
    # 以有辐照预报的时长近似日长，削弱长日照季节平均强度偏高的影响。
    length = np.maximum((f > 0).sum(1), 1)
    level = np.log1p(f.sum(1)/length * (48/length)**1.5)
    if not observed:
        return np.column_stack((level, _rough(f)))

    g = df.lmd_ghi.to_numpy().reshape(-1, 96)
    # 用预报辐照作权重取实测/预报的中位数，对应日内绝对误差最小的尺度。
    ratio = np.divide(g, f, out=np.ones_like(g, dtype=float), where=f > 0)
    order = ratio.argsort(axis=1)
    cumulative = np.take_along_axis(f, order, axis=1).cumsum(1)
    mid = (cumulative >= cumulative[:, -1:]/2).argmax(1)
    rows = np.arange(len(f))
    scale = np.log(np.clip(ratio[rows, order[rows, mid]], .5, 2.))
    return np.column_stack((level, _rough(f), _rough(g), scale))


def _emission(x, mu, var):
    """对角高斯。对缺失的后几维精确积分，只计算前面可见坐标的似然。"""
    m = x.shape[1]
    v = var[:, :m]
    logp = -.5*(np.log(2*np.pi*v) + (x[:, None, :]-mu[:, :m])**2 / v).sum(2)
    offset = logp.max(axis=1)
    return np.exp(logp-offset[:, None]), offset


def _train(x, k, seed):
    # 整个 EM 限于训练前缀。平滑概率只用于联合分布的参数估计。
    rng = np.random.default_rng(seed)
    key = x[:, 0] - .4*x[:, 2] + .25*x[:, 3] + rng.normal(0., .35, len(x))
    groups = np.array_split(key.argsort(), k)
    mu = np.array([x[ix].mean(0) for ix in groups])
    var = np.array([x[ix].var(0) for ix in groups]).clip(.12)
    trans = .65*np.eye(k) + .35/k
    prev = -np.inf
    converged = False
    for it in range(1, 81):
        b, offset = _emission(x, mu, var)
        alpha = np.empty_like(b)
        c = np.empty(len(x))
        prior = np.full(k, 1/k)
        for j in range(len(x)):
            f = prior*b[j]
            c[j] = f.sum()
            alpha[j] = f/c[j]
            prior = alpha[j] @ trans
        ll = float((np.log(c)+offset).sum())
        beta = np.ones_like(b)
        for j in range(len(x)-2, -1, -1):
            beta[j] = trans @ (b[j+1]*beta[j+1])/c[j+1]
        gamma = alpha*beta
        n = gamma.sum(0)
        converged = abs(ll-prev) < .001
        if converged or it == 80 or min(n) < 1:
            break
        prev = ll
        counts = trans*(alpha[:-1].T @ (b[1:]*beta[1:]/c[1:, None])) + .5
        trans = counts/counts.sum(axis=1, keepdims=True)
        mu = gamma.T @ x / n[:, None]
        var = (gamma.T @ (x**2) / n[:, None] - mu**2).clip(.04)
    ix = mu[:, 0].argsort()
    result = (mu[ix], var[ix], trans[ix][:, ix], n[ix]/n.sum())
    log = dict(seed=seed, iterations=it, converged=bool(converged),
               min_days=float(min(n)), train_loglik=ll)
    return result, log


def fit(train):
    """按训练似然在三个初值中选取有效解。各记忆长度共用同一拟合结果。"""
    models = {}
    for site, group in train.groupby("site"):
        data = group.sort_values("time")
        z = _weather(data, observed=True)
        loc, sd = z.mean(0), z.std(0).clip(1e-6)
        x = (z-loc)/sd
        states, diagnostics_by_k = {}, {}
        for k in ORDERS:
            runs = [_train(x, k, seed) for seed in SEEDS]
            valid = [(par, rec) for par, rec in runs if rec["min_days"] >= 1]
            if not valid:
                raise ValueError(f"{site}: no occupied {k}-state fit")
            states[k], winner = max(valid, key=lambda item: item[1]["train_loglik"])
            diagnostics_by_k[k] = dict(selected=winner["seed"], trials=[rec for _, rec in runs])
        models[site] = dict(loc=loc, sd=sd, null=float(np.median(z[:, -1])),
                            curve=_fit_response(data), states=states, log=diagnostics_by_k)
    return models


def _median(q, mu, std):
    # 同时对三种历史长度的混合分布求校准倍数的对数中位数。
    lo = np.full(len(q), mu.min())
    hi = np.full(len(q), mu.max())
    for _ in range(30):
        mid = (lo+hi)/2
        cdf = (q*ndtr((mid[:, None]-mu)/std)).sum(1)
        lo, hi = np.where(cdf < .5, mid, lo), np.where(cdf < .5, hi, mid)
    return (lo+hi)/2


def predict(models, history, forecast):
    """日初一次性预测，所有状态概率按当前例重置。输出未做容量截断的 MW。"""
    site = forecast.site.iloc[0]
    model = models[site]
    loc, sd = model["loc"], model["sd"]
    past = (_weather(history, observed=True)-loc)/sd
    today = (_weather(forecast, observed=False)-loc[:2])/sd[:2]
    f = forecast.nwp_ghi.to_numpy()
    temp = forecast.nwp_temp.to_numpy()
    cap = forecast.capacity_mw.to_numpy()

    def power(log_scale):
        return cap*(_response(f*np.exp(log_scale), temp) @ model["curve"])

    out = {"B_null": power(model["null"])}
    for k, (mu, var, trans, prior) in model["states"].items():
        b, _ = _emission(past, mu, var)
        visible, _ = _emission(today, mu, var)
        weights = []
        for days in MEMORY.values():
            q = prior
            for emission in b[len(b)-days:]:
                updated = q*emission
                q = (updated/updated.sum()) @ trans
            q = q*visible[0]
            weights.append(q/q.sum())
        med = _median(np.array(weights), mu[:, -1], np.sqrt(var[:, -1]))
        for name, val in zip(MEMORY, med):
            out[f"B_{name}{k}"] = power(loc[-1]+sd[-1]*val)
    return out


def diagnostics(models):
    report = {}
    for site, model in models.items():
        state = {str(k): dict(**model["log"][k], mean=mu.tolist(), variance=var.tolist(),
                              transition=trans.tolist(), prior=prior.tolist())
                 for k, (mu, var, trans, prior) in model["states"].items()}
        report[str(site)] = dict(states=state, null=model["null"], curve=model["curve"].tolist(),
                                 center=model["loc"].tolist(), sd=model["sd"].tolist())
    return report
