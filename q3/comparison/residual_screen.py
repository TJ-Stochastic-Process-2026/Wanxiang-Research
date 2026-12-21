"""从学生包 train.csv 复现第 2 轮 GLS 残差方向检验。独立于评分和三题统一入口。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / "experiments/q3"
CUTS = ((90, 181), (181, 273), (273, 365))
SITES = "ABC"


def quarter_features(data, cut, last, causal, residual):
    """只向拟合函数传递训练前缀，向预测函数传递单例历史及五列预报。"""
    prefix = data.loc[data.time.dt.dayofyear <= cut].copy()
    train_rows = []

    def collect(core, history, forecast, state, _observed):
        train_rows.append(residual.feature(core, history, forecast, state))

    # 保持原来的联合拟合和内层外推。筛查只取 GLS，省去无关的条件抽样。
    model = causal.fit(prefix, method="all", diagnostics=collect)
    core = model["core"]
    train = residual.stack(train_rows)
    if core["cutoff"] != cut or len(train_rows) != 3 * (cut - 60):
        raise ValueError("训练前缀或内层外推样本数不符")
    required = np.select([train["day"] <= 90, train["day"] <= 181], [60, 90], default=181)
    if (not np.array_equal(required, train["end"])
            or not np.all((train["day"] > train["end"]) & (train["day"] <= cut))):
        raise ValueError("内层估计越过预测起点")

    release = []
    for site in SITES:
        station = data.loc[data.site == site]
        for day in range(cut + 1, last + 1):
            start = (day - 1) * 96
            h = station.iloc[start - 672:start].reset_index(drop=True)
            f = station.iloc[start:start + 96][causal.COLUMNS].reset_index(drop=True)
            state = causal.latent_day(core, h, f)
            release.append(residual.feature(core, h, f, state))
    target = residual.stack(release)
    if not np.array_equal(target["day"], np.tile(np.arange(cut + 1, last + 1), 3)):
        raise ValueError("季度边界重复或缺样")
    return residual.normalize_scan(train, target), target


def contributions(features, target, truth):
    """沿用第 2 轮 screen_post.py 的特征顺序、加权方式和跨季连续七日块。"""
    x, u = features["x"], features["u"]
    active, h = features["active"], features["history_len"]
    names = (["site_A", "site_B", "site_C", "cos", "sin", "day"] + [f"dow{i}" for i in range(7)]
             + ["Wmean", "Wdiff", "Tbase", "Wsd", "Wmin", "Wmax", "W0", "W95", "Wnoon",
                "Wabsdiff", "p_clear", "p_variable", "p_overcast", "pmax", "irr", "scale"]
             + [f"hist_stat_{j}" for j in range(h)]
             + [f"{v}_{j}" for v in "NTW" for j in range(96)]
             + [f"lag{lag}_{v}_{j}" for lag in range(1, 8) for v in "NTGLP" for j in range(96)])
    if len(names) != x.shape[1]:
        raise ValueError("特征列不符")
    # 外层真值仅在此处用于记分。相同日期的三个站共享块号，最后一块含两天。
    rows = target["site"] * 365 + target["day"] - 1
    signed = np.sign(truth[rows] - target["b"]) * target["e"]
    block = (target["day"] - 91) // 7

    def aggregate(values):
        total = np.zeros((40, values.shape[1]))
        np.add.at(total, block, values)
        return total

    base = np.column_stack((np.ones(len(x)), x))
    arrays, columns = [], []
    phase = (np.arange(96) / 4 - 12) / 5
    for label, curve in (("level", 1), ("slope", phase), ("bend", phase**2 - .25)):
        arrays.append(aggregate(np.sum(signed * curve, axis=1, keepdims=True) * base))
        columns.extend(f"{label}:{name}" for name in ["constant", *names])
    local = [f"lag{lag}_{v}" for lag in range(1, 8) for v in "NTGLP"] + ["N", "T", "W", "latent", "env"]
    for shift in (-8, -4, -1, 0, 1, 4, 8):
        moved = np.roll(u, shift, axis=2)
        if shift < 0:
            moved[:, :, shift:] = 0
        elif shift > 0:
            moved[:, :, :shift] = 0
        arrays.append(aggregate(np.einsum("ij,ikj->ik", signed, moved)))
        columns.extend(f"shift{shift}:{name}" for name in local)
    for label in range(3):
        arrays.append(aggregate(signed.sum(1)[:, None] * base * (active == label)[:, None]))
        columns.extend(f"state{label}:{name}" for name in ["constant", *names])
    return columns, np.column_stack(arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="学生包原始 train.csv")
    parser.add_argument("--out", type=Path, required=True, help="仓库和输入目录以外的新目录")
    args = parser.parse_args()
    if not __debug__:
        parser.error("请保留历史模块的断言，不使用 -O")
    source, out = args.train.resolve(), args.out.resolve()
    if out.exists() or out.is_relative_to(ROOT) or out.is_relative_to(source.parent):
        parser.error("--out 应为仓库和学生包以外尚不存在的目录")
    expected = json.loads((RECORDS / "phase3.json").read_text(encoding="utf-8"))["files"]["train.csv"]
    if sha256(source.read_bytes()).hexdigest() != expected:
        parser.error("请提供学生包未修改的 train.csv")

    import pandas as pd
    from threadpoolctl import threadpool_limits

    sys.path[:0] = [str(ROOT / "q3/submission"), str(RECORDS / "methods")]
    import causal
    import residual_fixed as residual

    data = pd.read_csv(source, parse_dates=["time"])
    if list(data.site.unique()) != list(SITES) or len(data) != 365 * 3 * 96:
        raise ValueError("期望 2025 年三个场站的完整数据")
    for _, station in data.groupby("site", sort=False):
        if not np.array_equal(station.time, pd.date_range("2025-01-01", periods=365 * 96, freq="15min")):
            raise ValueError("站内时间序列断开或乱序")
    out.mkdir(parents=True)
    with threadpool_limits(limits=1):
        folds = [quarter_features(data, cut, last, causal, residual) for cut, last in CUTS]
    # 三折的全部预测和特征均已形成，再将完整真值用于残差统计。
    ordered = data.sort_values(["site", "time"])
    truth = (ordered.power_mw.to_numpy() / ordered.capacity_mw.to_numpy()).reshape(-1, 96)
    total = np.zeros((40, 23038))
    names = None
    for features, target in folds:
        cols, values = contributions(features, target, truth)
        if len(set(cols)) != 23038 or (names is not None and cols != names):
            raise ValueError("检验方向不一致")
        names = cols
        total += values
    mat = total / np.maximum(np.linalg.norm(total, axis=0), 1e-10)
    score = mat.sum(axis=0)
    rng = np.random.default_rng(1801)
    maxima = np.concatenate([np.max(np.abs(rng.choice([-1., 1.], (100, 40)) @ mat), axis=1)
                             for _ in range(50)])
    pv = (5001 - np.searchsorted(np.sort(maxima), np.abs(score), side="left")) / 5001
    result = pd.DataFrame({"feature": names, "score": score, "maxT_p": pv})
    result = result.sort_values("score", key=abs, ascending=False)
    result.to_csv(out / "screen.csv", mode="x", index=False)
    with (out / "maxima.json").open("x", encoding="utf-8") as stream:
        json.dump(maxima.tolist(), stream, allow_nan=False)

    # 比较按特征名对齐，避免并列排序造成误报。先保留输出，再报告差异。
    archive = RECORDS / "study_02"
    ref = pd.read_csv(archive / "screen.csv", float_precision="round_trip").set_index("feature")
    actual = result.set_index("feature").reindex(ref.index)
    expected_max = json.loads((archive / "evidence.json").read_text(encoding="utf-8"))["maxima"]
    for x, y in [(actual.score, ref.score), (maxima, expected_max)]:
        np.testing.assert_allclose(x, y, atol=1e-8, rtol=0, equal_nan=False)
    np.testing.assert_array_equal(actual.maxT_p, ref.maxT_p)
    print(f"{len(result):,} 项与存档一致，最小校正 p = {pv.min():.6f}，拒绝 {int((pv < .05).sum())} 项")


if __name__ == "__main__":
    main()
