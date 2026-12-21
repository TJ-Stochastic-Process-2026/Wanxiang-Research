"""日初预报形状校准。两组树共享训练样本、损失、功率响应和种子。"""

import lightgbm as lgb
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import solar


SEEDS = (2026, 3407, 2027)
ROUNDS = 96
PARAMS = dict(
    objective="regression_l1", max_depth=3, num_leaves=8, learning_rate=0.06,
    min_data_in_leaf=128, feature_fraction=0.8, max_bin=63, num_threads=1,
    deterministic=True, force_col_wise=True, verbosity=-1,
)


def _days(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, 96)


def _level(g, envelope):
    return g.sum(axis=1) / np.maximum(envelope.sum(axis=1), 1)


def _variation(g):
    return np.abs(np.diff(g, axis=1)).sum(axis=1) / np.maximum(g.sum(axis=1), 1)


def _smooth(f, width):
    # 仅在已发布的当日预报内居中平滑，两端重复当日边界值。
    padded = np.pad(f, ((0, 0), (width // 2, width // 2)), mode="edge")
    return sliding_window_view(padded, width, axis=1).mean(axis=-1)


def _issued(f, temperature):
    """每站每天 96 × 17。所有坐标只使用本日两条预报。"""
    h, coords = solar._geometry(f)
    valid = (h > 70) & (f > 0)
    quantiles = np.zeros((len(f), 3))
    for i, mask in enumerate(valid):
        if mask.any():
            quantiles[i] = np.quantile(f[i, mask] / h[i, mask], [0.25, 0.5, 0.75])
    lit = f > 0
    first = lit.argmax(axis=1)
    span = np.maximum(1, 96 - lit[:, ::-1].argmax(axis=1) - first)
    phase = np.clip((np.arange(96) - first[:, None] + 0.5) / span[:, None], 0, 1)
    mean3, mean9 = _smooth(f, 3), _smooth(f, 9)
    extra = np.stack(np.broadcast_arrays(
        quantiles[:, 0:1], quantiles[:, 1:2], quantiles[:, 2:3],
        _variation(f)[:, None], mean3, f - mean3, mean9, f - mean9,
        span[:, None], phase, temperature,
    ), axis=-1)
    return h, valid, np.concatenate((coords, extra), axis=-1)


def _history(prior, today_level, today_temp):
    """第 i 个目标日仅用 prior 中第 i 至 i+6 天，即目标日前七天。"""
    h, _ = solar._geometry(_days(prior, "nwp_ghi"))
    g = _days(prior, "lmd_ghi")
    level = sliding_window_view(_level(g, h), 7)
    variation = sliding_window_view(_variation(g), 7)
    temp = _days(prior, "lmd_temp").mean(axis=1)
    yesterday, week = level[:, -1], level.mean(axis=1)
    return np.column_stack((
        yesterday, week, variation[:, -1], variation.mean(axis=1),
        today_temp.mean(axis=1) - temp[6:], today_level - yesterday, today_level - week,
    ))


def _train(x, y, weight):
    # H 加权的相对残差 L1 等于对应时隙的绝对辐照误差。
    trees = {}
    for seed in SEEDS:
        data = lgb.Dataset(x, label=y, weight=weight)
        params = dict(PARAMS, seed=seed, feature_fraction_seed=seed)
        trees[seed] = lgb.train(params, data, num_boost_round=ROUNDS)
    return trees


def fit(train):
    curves, rows, memory, labels, weights = {}, [], [], [], []
    for site, data in train.groupby("site"):
        df = data.sort_values("time")
        curves[site] = solar._response(
            df.lmd_ghi.to_numpy(float), df.lmd_temp.to_numpy(float),
            (df.power_mw / df.capacity_mw).to_numpy(), "phys",
        )
        # 两版树均剔除每站前七天。第一个历史窗止于第七天，最后一个止于倒数第二天。
        targets = df.iloc[7 * 96:]
        f, t = _days(targets, "nwp_ghi"), _days(targets, "nwp_temp")
        h, valid, x = _issued(f, t)
        hist = _history(df.iloc[:-96], _level(f, h), t)
        rows.append(x[valid])
        memory.append(hist[np.nonzero(valid)[0]])
        labels.append((_days(targets, "lmd_ghi")[valid] - f[valid]) / h[valid])
        weights.append(h[valid])
    x = np.vstack(rows)
    y, weight = np.concatenate(labels), np.concatenate(weights)
    full = _train(np.column_stack((x, np.vstack(memory))), y, weight)
    nohist = _train(x, y, weight)
    return {"curves": curves, "full": full, "nohist": nohist}


def predict(models, history, forecast):
    f, t = _days(forecast, "nwp_ghi"), _days(forecast, "nwp_temp")
    h, _, x = _issued(f, t)
    hist = _history(history, _level(f, h), t)
    full_x = np.column_stack((x[0], np.repeat(hist, 96, axis=0)))
    curve = models["curves"][forecast.site.iloc[0]]
    capacity = forecast.capacity_mw.to_numpy(float)

    def power(delta):
        corrected = f[0] + np.minimum(1, h[0] / 100) * h[0] * delta
        g = np.where(f[0] > 0, np.maximum(0, corrected), 0)
        fraction = solar._features(g, t[0], "phys") @ curve
        return np.clip(fraction, 0, 1) * capacity

    # 先在辐照残差尺度等权平均，再做弱光收缩、非线性功率转换和限幅。
    full = [models["full"][s].predict(full_x, num_threads=1) for s in SEEDS]
    nohist = [models["nohist"][s].predict(x[0], num_threads=1) for s in SEEDS]
    return {
        "T_profile": power(np.mean(full, axis=0)),
        "T_nohist": power(np.mean(nohist, axis=0)),
        **{f"T_s{s}": power(delta) for s, delta in zip(SEEDS, full)},
    }
