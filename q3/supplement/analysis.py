"""按预测日配对核算补充验证。只接收已存档的逐点预测，不拟合或选择模型。"""
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["panel", "fold", "site", "time", "capacity_mw", "power_mw"]
SITES = ["A", "B", "C"]
BASE = "C_smooth"
CORE = {BASE, "SeasonalNaive", "solution", "C_match1", "D_tree", "E_duo", "C_day", "C_linear",
        "T_profile", "T_nohist", "T_s2026", "T_s3407", "T_s2027", "E_profile", "E_nohist"}
EXTRA = [("E_profile", "T_profile"), ("T_profile", "T_nohist"),
         ("E_profile", "solution"), (BASE, "solution")]
BLOCKS = {"main": (1, 2, 3), "cold": (1, 2, 3), "long": (1, 2, 3),
          "dense": (8,), "fixed85": (2,)}
SEED, DRAWS, TOL = 3407, 10_000, 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_calendar(name, calendar):
    """calendar holds one sorted row per target day, after checking all station keys."""
    folds = {"cold": [-1, 0], "long": [1, 2]}.get(name, list(range(1, 7)))
    per_fold = {"dense": 21, "long": 12}.get(name, 4)
    require(np.array_equal(calendar.fold, np.repeat(folds, per_fold)), f"{name}: fold calendar")
    dates = pd.DatetimeIndex(calendar.date)
    if name == "cold":
        require(dates.equals(pd.date_range("2025-01-29", periods=8, freq="8D")), "cold: dates")
        return
    offsets = [32 * i + d for i in range(6) for d in range(8, 33)
               if (d % 8 != 0) == (name == "dense")]
    expected = pd.Timestamp("2025-03-26") + pd.to_timedelta(offsets, unit="D")
    require(dates.equals(expected), f"{name}: unexpected target days")


def score(frame, name, columns):
    """Check 3 × 96 every date. Shape of score array is date × site × model."""
    models = [m for m in columns if not frame[m].isna().all()]
    require(name != "main" or models == columns, "main: missing model")
    require(CORE.issubset(models), f"{name}: missing core methods")
    frame = frame.sort_values(["time", "site"]).copy()
    frame["date"] = frame.time.dt.normalize()
    calendar = frame[["date", "fold"]].drop_duplicates().reset_index(drop=True)
    require(calendar.date.is_unique, f"{name}: multiple folds on one date")
    check_calendar(name, calendar)
    n = len(calendar)
    require(len(frame) == n * 3 * 96, f"{name}: point count")
    expected = np.repeat(calendar.date.to_numpy(), 96) + np.tile(
        pd.timedelta_range("0min", periods=96, freq="15min").to_numpy(), n)
    require(np.array_equal(frame.time.to_numpy(), np.repeat(expected, 3))
            and np.array_equal(frame.site, np.tile(SITES, n * 96)), f"{name}: point keys")
    capacity = frame.capacity_mw.to_numpy(float)
    require(np.array_equal(capacity, np.tile([8, 15, 25], n * 96)), f"{name}: capacity")
    observed = frame.power_mw.to_numpy(float)
    forecast = frame[models].to_numpy(float)
    require(np.isfinite(forecast).all() and np.isfinite(observed).all(), f"{name}: missing value")
    require((forecast >= -TOL).all() and (forecast <= capacity[:, None] + TOL).all(),
            f"{name}: outside capacity")
    for mix, member in (("E_profile", "T_profile"), ("E_nohist", "T_nohist")):
        np.testing.assert_allclose(frame[mix], (frame[BASE] + frame[member]) / 2,
                                   atol=TOL, rtol=0)
    loss = np.abs(forecast - observed[:, None]) * 100 / capacity[:, None]
    cases = loss.reshape(n, 96, 3, len(models)).mean(axis=1)
    require(np.isfinite(cases).all(), f"{name}: invalid score")
    # Independent order of aggregation, following the station-level scoring rule.
    for k, site in enumerate(SITES):
        mask = frame.site.eq(site).to_numpy()
        mae = np.abs(forecast[mask] - observed[mask, None]).mean(axis=0)
        np.testing.assert_allclose(cases[:, k].mean(axis=0), mae * 100 / capacity[mask][0],
                                   atol=1e-11, rtol=1e-12)
    keys = frame[["time", "site", "capacity_mw", "power_mw"]].reset_index(drop=True)
    return models, calendar, cases, keys


def resample(calendar, name, block):
    """Each draw samples complete dates. Dense windows keep all six strata balanced."""
    rng = np.random.default_rng(SEED)
    groups = calendar.groupby("fold").indices.values() if name == "dense" else [np.arange(len(calendar))]
    columns = []
    for group in groups:
        n = len(group)
        start = rng.integers(n, size=(DRAWS, (n + block - 1) // block))
        index = ((start[:, :, None] + np.arange(block)) % n).reshape(DRAWS, -1)[:, :n]
        columns.append(group[index])
    return np.column_stack(columns)


def leave_out(x):
    means = (x.sum() - x) / (len(x) - 1)
    return means.min(), means.max()


def paired_stats(diff, nfold):
    """Delta in percentage points. All folds in a panel have the same date count."""
    by_fold = diff.reshape(nfold, -1).mean(axis=1)
    dmin, dmax = leave_out(diff)
    fmin, fmax = leave_out(by_fold)
    return dict(delta=diff.mean(), wins=int((diff < -TOL).sum()),
                ties=int((np.abs(diff) <= TOL).sum()), better_folds=int((by_fold < -TOL).sum()),
                worst_fold_delta=by_fold.max(), omit_date_min=dmin, omit_date_max=dmax,
                omit_fold_min=fmin, omit_fold_max=fmax)


def summarize(name, models, calendar, cases, records):
    nfold = calendar.fold.nunique()
    base = models.index(BASE)
    daily = cases.mean(axis=1)
    dates = calendar.date.dt.strftime("%Y-%m-%d")
    for m, model in enumerate(models):
        key = dict(panel=name, model=model)
        delta = daily[:, m] - daily[:, base]
        for i, (fold, date) in enumerate(zip(calendar.fold, dates)):
            day = dict(**key, fold=fold, date=date)
            for j, site in enumerate(SITES):
                value = cases[i, j, m]
                records["cases"].append(dict(**day, site=site, nmae=value,
                                             delta=value - cases[i, j, base]))
            records["daily"].append(dict(**day, macro=daily[i, m], delta=delta[i],
                                         **dict(zip(SITES, cases[i, :, m]))))
        for fold, ids in calendar.groupby("fold").indices.items():
            records["folds"].append(dict(
                **key, fold=fold, dates=len(ids), macro=daily[ids, m].mean(),
                delta=delta[ids].mean(), better_dates=int((delta[ids] < -TOL).sum()),
                **dict(zip(SITES, cases[ids, :, m].mean(axis=0)))))
        stats = paired_stats(delta, nfold)
        stats["better_dates"] = stats.pop("wins")
        records["summary"].append(dict(**key, dates=len(calendar), macro=daily[:, m].mean(),
                                       **dict(zip(SITES, cases[:, :, m].mean(axis=0))), **stats))

    pairs = [(m, BASE) for m in models if m != BASE]
    pairs.extend((a, b) for a, b in EXTRA if a in models and b in models)
    for candidate, reference in pairs:
        i, j = models.index(candidate), models.index(reference)
        difference = cases[:, :, i] - cases[:, :, j]
        for kind, choose in (("min", np.argmin), ("max", np.argmax)):
            d, s = np.unravel_index(choose(difference), difference.shape)
            records["extremes"].append(dict(
                panel=name, candidate=candidate, reference=reference, kind=kind,
                fold=calendar.fold[d], date=dates[d], site=SITES[s], nmae=cases[d, s, i],
                reference_nmae=cases[d, s, j], delta=difference[d, s]))
    for block in BLOCKS[name]:
        indices = resample(calendar, name, block)
        for candidate, reference in pairs:
            i, j = models.index(candidate), models.index(reference)
            diff = daily[:, i] - daily[:, j]
            station = (cases[:, :, i] - cases[:, :, j]).mean(axis=0)
            lo, hi = np.quantile(diff[indices].mean(axis=1), [.025, .975])
            records["contrasts"].append(dict(
                panel=name, candidate=candidate, reference=reference, block=block,
                dates=len(calendar), **paired_stats(diff, nfold), lo=lo, hi=hi,
                **dict(zip(SITES, station))))


def compare_periods(panels, records):
    """Hold the dates and observations fixed, then vary the available fit prefix."""
    old, original, regular, truth = panels["main"]
    for name in ("long", "fixed85"):
        models, calendar, scores, keys = panels[name]
        pd.testing.assert_frame_equal(keys, truth, check_exact=True)
        for j, model in enumerate(models):
            ref = regular[:, :, old.index(model)]
            curr = scores[:, :, j]
            diff = curr - ref
            key = dict(panel=name, reference_panel="main", model=model)
            for i, date in enumerate(calendar.date.dt.strftime("%Y-%m-%d")):
                records["cross_daily"].append(dict(
                    **key, date=date, fold=calendar.fold[i], main_fold=original.fold[i],
                    macro=curr[i].mean(), main_macro=ref[i].mean(), delta=diff[i].mean(),
                    **dict(zip(SITES, diff[i]))))
            records["cross_summary"].append(dict(
                **key, dates=len(calendar), macro=curr.mean(), main_macro=ref.mean(),
                **paired_stats(diff.mean(axis=1), calendar.fold.nunique()),
                **dict(zip(SITES, diff.mean(axis=0)))))


def main(run):
    started = datetime.now().astimezone().isoformat()
    t0 = time.perf_counter()
    source = run / "predictions.csv"
    digest = sha(source)
    df = pd.read_csv(source, float_precision="round_trip", parse_dates=["time"])
    require(list(df.columns[:len(KEYS)]) == KEYS, "prediction header")
    require(set(df.panel) == set(BLOCKS), "panel labels")
    require(df.time.dt.tz is None and not df[KEYS].isna().any().any(), "incomplete keys")
    columns = list(df.columns[len(KEYS):])
    records = {k: [] for k in ("cases", "daily", "summary", "folds", "contrasts",
                               "cross_daily", "cross_summary", "extremes")}
    panels = {}
    for name in BLOCKS:
        panels[name] = score(df.loc[df.panel == name], name, columns)
        summarize(name, *panels[name][:3], records)
    compare_periods(panels, records)
    require(sha(source) == digest, "predictions changed during analysis")
    out = run / "analysis"
    out.mkdir()
    for key, rows in records.items():
        pd.DataFrame(rows).to_csv(out / f"{key}.csv", index=False, encoding="utf-8")
    meta = dict(started=started, seconds=time.perf_counter()-t0, seed=SEED, draws=DRAWS,
                blocks=BLOCKS, tolerance=TOL, interval=[.025, .975],
                note="误差单位 %。差值为候选减对照，单位百分点。跨时段对照按同日同站减 main。"
                     "区间描述配对日期变动，未校正多重比较，不能视作新的独立检验。",
                script_sha256=sha(Path(__file__)), predictions_sha256=digest,
                methods={k: p[0] for k, p in panels.items()},
                rows={k: len(v) for k, v in records.items()},
                files={p.name: sha(p) for p in sorted(out.glob("*.csv"))})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(meta["rows"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
