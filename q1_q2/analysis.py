"""Post-processing only. Jointly resample whole, chronologically adjacent PVOD windows."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

H = 96
RF = "AutoRandomForest"


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distance(past):
    """Only the last 192 observations at or before the issue time are eligible."""
    a, b = np.maximum(past[-2*H:], 0).reshape(2, H)
    total = (a + b).sum()
    return float(abs(a - b).sum() / total) if total else 0.0


def predictions(run, split, models):
    src = run / "official"
    opts = dict(parse_dates=["ds", "origin"], float_precision="round_trip")
    if split == "validation":
        df = pd.concat([pd.read_csv(src / f"validation_{m}.csv", **opts) for m in models])
    else:
        df = pd.read_csv(src / "test_comparison_forecasts.csv", **opts)
    df = df[df.model.isin(models)]
    require(df.unique_id.eq("PVOD").all() and len(df) == len(models)*32*H, "Station or length")
    result = df.pivot(index=["origin", "lead", "ds", "y"], columns="model", values="y_pred")
    require(len(result) == 32*H and np.isfinite(result.values).all(), "Incomplete paired data")
    return result[models].reset_index()


def bootstrap(windows, models, plan):
    """Differences are left minus right. Resample all methods and labels together."""
    rng = np.random.default_rng(plan["seed"])
    n = len(windows)
    x = windows[[m + "_mae" for m in models]].to_numpy()
    high = (windows.scenario == "high").to_numpy()
    results = []

    def add(label, left, right, estimate, samples, wins=None):
        valid = samples[np.isfinite(samples)]
        lo, hi = np.quantile(valid, [.025, .975])
        results.append(dict(block=length, scenario=label, left=left, right=right,
                            delta=estimate, lo=lo, hi=hi, wins=wins,
                            resamples=len(samples), skipped=len(samples)-len(valid)))

    for length in plan["lengths"]:
        anchors = rng.integers(n, size=(plan["replicates"], (n+length-1)//length))
        idx = ((anchors[:, :, None] + np.arange(length)) % n).reshape(len(anchors), -1)[:, :n]
        levels = {}
        for label, mask in [("all", np.ones(n, dtype=bool)), ("low", ~high), ("high", high)]:
            obs = x[mask].mean(axis=0)
            weights = mask[idx]
            counts = weights.sum(axis=1, keepdims=True)
            values = (x[idx] * weights[:, :, None]).sum(axis=1) / np.where(counts, counts, np.nan)
            levels[label] = (obs, values)
            for i, j in itertools.combinations(range(len(models)), 2):
                add(label, models[j], models[i], obs[j]-obs[i], values[:, j]-values[:, i],
                    int((x[mask, j] < x[mask, i]).sum()))
        for i, model in enumerate(models):
            add("high-low", model, model, levels["high"][0][i]-levels["low"][0][i],
                levels["high"][1][:, i]-levels["low"][1][:, i])
    return pd.DataFrame(results)


def analyze(runs, output, csv_file, cfg):
    main_run = runs[0]
    models = cfg["models"]
    seeds = [cfg["primary_seed"], *cfg["sensitivity_seeds"]]
    raw = pd.read_csv(csv_file, parse_dates=["date_time"]).sort_values("date_time")
    station = raw.drop_duplicates("date_time").set_index("date_time")
    gaps = station.index.to_series().diff() > pd.Timedelta(minutes=15)
    station = station.loc[gaps[gaps].index[-1]:]
    t = station.index
    require(len(t) == 15802 and t.equals(pd.date_range(t[0], periods=len(t), freq="15min")), "Grid")
    g = station.lmd_totalirrad.to_numpy()
    require(np.isfinite(g).all(), "Nonfinite irradiance")
    a, b = 9481, 12641
    train_starts = np.arange(a - 91*H, a, H)
    calibration = pd.DataFrame({"origin": t[train_starts-1], "D": [distance(g[:s]) for s in train_starts]})
    threshold = float(calibration.D.median())
    scales = station.power.diff(H).abs().expanding().mean()
    windows, metrics, sensitivity = [], [], []
    for split, edge in [("validation", a), ("test", b)]:
        frame = predictions(main_run, split, models)
        N = len(frame)
        require(pd.DatetimeIndex(frame.ds).equals(t[edge:edge+N]), "Scoring timestamps")
        np.testing.assert_allclose(frame.y, station.power.iloc[edge:edge+N], rtol=0, atol=1e-12)
        starts = edge + np.arange(32)*H
        np.testing.assert_array_equal(frame.origin, t[starts-1].repeat(H))
        np.testing.assert_array_equal(frame.lead, np.tile(np.arange(1, H+1), 32))
        w = pd.DataFrame({"split": split, "origin": t[starts-1], "start": t[starts],
                          "end": t[starts+H-1], "D": [distance(g[:s]) for s in starts]})
        w["scenario"] = np.where(w.D <= threshold, "low", "high")
        # Observed target-day irradiance is attached only after labeling, for diagnosis.
        w["D_realized"] = [distance(g[:s+H]) for s in starts]
        w["scale"] = scales.iloc[starts-1].to_numpy()
        require(set(w.scenario) == {"low", "high"} and (w.scale > 0).all(), "Scene or scale")
        for m in models:
            err = (frame[m] - frame.y).to_numpy().reshape(32, H)
            w[m+"_mae"] = abs(err).mean(axis=1)
            w[m+"_rmse"] = np.sqrt((err**2).mean(axis=1))
            w[m+"_mase"] = w[m+"_mae"] / w.scale
        w["mean_mae"] = w[[m+"_mae" for m in models]].mean(axis=1)
        worst = int(w.mean_mae.idxmax())
        main_scores = pd.read_csv(main_run / "official" /
            ("validation_scores.csv" if split == "validation" else "test_comparison_scores.csv")
        ).set_index("model")
        for label in ["all", "low", "high", "omit_worst"]:
            if label == "omit_worst" and split != "test":
                continue
            mask = {"all": np.ones(len(w), bool), "omit_worst": w.index != worst}.get(
                label, (w.scenario == label).to_numpy())
            for m in models:
                sub = w.loc[mask]
                values = [sub[m+"_mae"].mean(), np.sqrt((sub[m+"_rmse"]**2).mean()), sub[m+"_mase"].mean()]
                if label == "all":
                    np.testing.assert_allclose(values, main_scores.loc[m, ["mae", "rmse", "mean_mase"]].astype(float),
                                               rtol=0, atol=1e-12)
                metrics.append([split, label, m, len(sub), len(sub)*H, *values])
        for run, seed in zip(runs, seeds, strict=True):
            other = predictions(run, split, [RF])
            pd.testing.assert_frame_equal(other[["origin", "lead", "ds", "y"]], frame[["origin", "lead", "ds", "y"]])
            err = (other[RF]-frame.y).to_numpy().reshape(32,H)
            for label in ["all", "low", "high"]:
                sample = err if label == "all" else err[w.scenario == label]
                sensitivity.append([split, label, seed, abs(sample).mean(), np.sqrt((sample**2).mean())])
        windows.append(w)
        if split == "test":
            paired = bootstrap(w, models, cfg["bootstrap"])
            s = starts[worst]
            case = frame.iloc[worst*H:(worst+1)*H].reset_index(drop=True).copy()
            case["irradiance"] = g[s:s+H]
            case["previous_irradiance"] = g[s-H:s]
            case["mean_ae"] = abs(case[models].sub(case.y, axis=0)).mean(axis=1)
            i = int(case.mean_ae.rolling(8).mean().idxmax())-7
            case["selected_2h"] = case.index.to_series().between(i, i+7)
            segment = case.loc[case.selected_2h]
            np.testing.assert_allclose(case.mean_ae.mean(), w.at[worst, "mean_mae"], rtol=0, atol=1e-12)
            summary = dict(threshold=threshold, origin=str(w.at[worst,"origin"]),
                           start=str(segment.ds.iloc[0]), end=str(segment.ds.iloc[-1]),
                           mean_ae=float(segment.mean_ae.mean()), total_share=float(segment.mean_ae.sum()/case.mean_ae.sum()),
                           segment_means=segment[["y", *models, "irradiance", "previous_irradiance"]].mean().to_dict(),
                           segment_mae=abs(segment[models].sub(segment.y, axis=0)).mean().to_dict(),
                           test_spearman={key: float(w[key].rank().corr(w.mean_mae.rank()))
                                          for key in ["D", "D_realized"]})
    metrics = pd.DataFrame(metrics, columns=["split","scenario","model","windows","points","mae","rmse","mean_mase"])
    ranks = metrics.query("split == 'validation' and scenario == 'all'").sort_values(["mae","model"]).model.tolist()
    require(ranks == json.loads((main_run / "official/selection.json").read_text(encoding="utf-8"))["selected_models"],
            "Selection")
    metrics["validation_rank"] = metrics.model.map({m:i+1 for i,m in enumerate(ranks)})
    out = output
    out.mkdir(parents=True)
    sensitivity = pd.DataFrame(sensitivity, columns=["split","scenario","seed","mae","rmse"])
    for file, table in [("train_threshold", calibration), ("windows", pd.concat(windows)), ("metrics", metrics),
                        ("paired_blocks", paired), ("forest_seeds", sensitivity), ("case", case)]:
        table.to_csv(out / (file + ".csv"), index=False)
    summary.update(script_sha256=sha(Path(__file__)), runs=[p.name for p in runs],
                   files={p.name:sha(p) for p in out.glob("*.csv")})
    (out / "analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def diagnose(run,csv_file,cfg):
    models = cfg["models"]
    w = pd.read_csv(run/"analysis/windows.csv").query("split=='test'").reset_index(drop=True)
    pred = pd.read_csv(run/"official/test_comparison_forecasts.csv", float_precision="round_trip")
    points = pred.pivot(index=["origin","lead","ds","y"], columns="model", values="y_pred").reset_index()
    raw = pd.read_csv(csv_file)
    # Only test timestamps are needed. The historical duplicate is outside this range.
    g = raw[raw.date_time.isin(points.ds)].set_index("date_time", verify_integrity=True)
    g = g.loc[points.ds].reset_index(drop=True)
    np.testing.assert_allclose(g.power, points.y, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(points.origin, np.repeat(w.origin.to_numpy(), 96))
    e = points[models].sub(points.y, axis=0)
    mae = e.abs().groupby(points.origin).mean()
    np.testing.assert_allclose(mae, w[[m+"_mae" for m in models]], rtol=0, atol=1e-12)
    results = {}
    if not g.lmd_totalirrad.ge(0).all():
        raise ValueError("Missing or negative irradiance")
    excess = e.AutoRandomForest.abs()-e.SeasonalNaive.abs()
    for key, mask in [("zero", g.lmd_totalirrad==0), ("positive", g.lmd_totalirrad>0)]:
        sub = e[mask]
        results[key] = dict(n=len(sub), y_max=float(points.y[mask].max()), mae=sub.abs().mean().to_dict(),
                            bias=sub.mean().to_dict(), forest_min=float(points.AutoRandomForest[mask].min()),
                            fraction_of_forest_excess=float(excess[mask].sum()/excess.sum()))
    # Pair the difference of scenario differences within each circular block resample.
    plans = cfg["bootstrap"]
    rng = np.random.default_rng(plans["seed"])
    high = (w.scenario=="high").to_numpy()
    contrast = {}
    for length in plans["lengths"]:
        anchors = rng.integers(32, size=(plans["replicates"], (32+length-1)//length))
        idx = ((anchors[:,:,None]+np.arange(length)) % 32).reshape(len(anchors),-1)[:,:32]
        out = {}
        for m in ["SeasonalNaive","AutoRidge"]:
            d = (mae[m]-mae.Median7).to_numpy()
            def gap(ix):
                flags = high[ix]
                return (np.sum(d[ix]*flags,axis=1)/np.sum(flags,axis=1)
                        -np.sum(d[ix]*(~flags),axis=1)/np.sum(~flags,axis=1))
            lo, hi = np.quantile(gap(idx), [.025,.975])
            out[m+"_minus_Median7"] = dict(high_minus_low=gap(np.arange(32)[None,:])[0], lo=lo, hi=hi)
        contrast[length] = out
    start = int(w.mean_mae.idxmax())
    follow = []
    for j in range(start,min(start+3,len(w))):
        mask = points.origin==w.origin[j]
        follow.append(dict(origin=w.origin[j], mean_y=float(points.y[mask].mean()),
                           mean_irradiance=float(g.lmd_totalirrad[mask].mean()),
                           bias=e[mask].mean().to_dict(), mae=mae.iloc[j].to_dict()))
    result = dict(posthoc=True, irradiance=results, interaction=contrast, worst_and_following=follow)
    (run/"analysis/diagnosis.json").write_text(json.dumps(result, allow_nan=False, indent=2), encoding="utf-8")
