"""Replay the two station00 experiments, using the recorded MLForecast configurations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "fixed.json").read_text(encoding="utf-8"))
H = CFG["forecast"]["h"]
RF = "AutoRandomForest"
RIDGE = "AutoRidge"
FREQ = "15min"


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Network access is not part of this experiment")


def config(name, trial, seed):
    from mlforecast.lag_transforms import ExponentiallyWeightedMean
    from mlforecast.target_transforms import Differences, LocalStandardScaler

    # The historical featureless proposal has no forecast and counts against the budget.
    f = CFG["transform"][trial]
    p = CFG["replay_trials"][name][trial]
    if name == RF:
        p = dict(CFG["forest"], random_state=seed, **p)
    lag_transform = None
    if "lag1_ewm_alpha" in f:
        lag_transform = {1: [ExponentiallyWeightedMean(alpha=f["lag1_ewm_alpha"])]}
    opts = dict(lags=[f["lag"]] if "lag" in f else None,
                target_transforms=[Differences(f["differences"]), LocalStandardScaler()],
                lag_transforms=lag_transform, date_features=None, num_threads=1)
    return dict(model_params=p, mlf_init_params=opts, mlf_fit_params={})


def base(name):
    from mlforecast.auto import AutoRandomForest, AutoRidge
    return {RF: AutoRandomForest, RIDGE: AutoRidge}[name]()


def fixed(name, seed):
    from eneygyexpert.native_automl import FixedMLForecastWindowAdapter
    return FixedMLForecastWindowAdapter(
        base(name), best_config=config(name, CFG["selected_trial"][name], seed),
        alias=name, context_length=CFG["context"])


def inner_score(job):
    """Evaluate one recorded proposal by expanding-window refits on the train prefix only."""
    sys.addaudithook(offline)
    from mlforecast import MLForecast
    import numpy as np
    name, seed, trial, frame = job
    start = time.monotonic()
    cfg = config(name, trial, seed)
    feature_keys = ["lags", "lag_transforms", "date_features"]
    values = []
    if any(cfg["mlf_init_params"][k] is not None for k in feature_keys):
        model = base(name).model.set_params(**cfg["model_params"])
        mlf = MLForecast(models={"model": model}, freq=FREQ, **cfg["mlf_init_params"])
        for edge in range(len(frame) - 91 * H, len(frame), H):
            mlf.fit(frame.iloc[:edge], **cfg["mlf_fit_params"])
            pred = mlf.predict(h=H)
            true = frame.iloc[edge:edge + H]
            np.testing.assert_array_equal(pred.ds.to_numpy(), true.ds.to_numpy())
            values.append(float(np.abs(pred.model.to_numpy() - true.y.to_numpy()).mean()))
    return dict(name=name, seed=seed, trial=trial, folds=len(values), per_fold_mae=values,
                mean_mae=float(np.mean(values)) if values else None,
                status="evaluated" if values else "no_features (+inf)",
                seconds=time.monotonic() - start)


def median7():
    import numpy as np
    from eneygyexpert.window_models import ModelCapabilities

    class Median7:
        """Pointwise median of the last seven complete 96-step cycles, single PVOD series."""
        alias = "Median7"
        capabilities = ModelCapabilities(min_history=672, context_length=672)

        def get_params(self):
            return {"cycles": 7, "period": 96, "aggregation": "median"}

        def fit_frozen(self, window, freq):
            return self

        def forecast(self, window, freq):
            past = window.history
            future = window.future_covariates.copy()
            if len(past) != 672 or len(future) != 96 or past.unique_id.nunique() != 1:
                raise ValueError("Expected seven days of one station")
            future[self.alias] = np.median(past.y.to_numpy().reshape(7, 96), axis=0)
            return future

    return Median7()


def run(frame, question, seed, dest):
    from eneygyexpert.data import ForecastData
    from eneygyexpert.pipeline import train_validation_test
    from eneygyexpert.rolling_models import create_model
    from eneygyexpert.rolling_models.report import save_pipeline_result
    from eneygyexpert.rolling_models.plotting import plot_test_windows

    def naive():
        return create_model("SeasonalNaive", season_length=H)

    if question == 1:
        # Same data contract as the official multi-model script. Both models only use y.
        measured = tuple(c for c in frame if c.startswith("lmd_"))
        nwp = tuple(c for c in frame if c.startswith("nwp_"))
        data = ForecastData(frame, FREQ, historical_covariate_cols=measured + nwp,
                            future_covariate_cols=nwp,
                            future_covariates=frame[["unique_id", "ds", *nwp]])
        models = [naive(), fixed(RIDGE, None)]
    else:
        data = ForecastData(frame[["ds", "y", "unique_id"]], FREQ)
        forest = fixed(RF, seed)
        if seed == CFG["primary_seed"]:
            models = [naive(), median7(), fixed(RIDGE, None), forest]
        else:
            models = [forest]
    if any(m.capabilities.tuning_mode != "fixed" for m in models):
        raise ValueError("Replay requires fixed estimators")
    options = dict(CFG["forecast"], top_k=len(models))
    result = train_validation_test(data, models, **options)
    if result.inner_n_windows != 91 or any(result.tuning_logs.values()):
        raise ValueError("Unexpected protocol or tuning")
    out = save_pipeline_result(result, dest / "official")
    if question == 1:
        plot_test_windows(data, result.test_results, out, context_length=CFG["context"], **CFG["plot"])
    print(dest.name, result.selected_models, flush=True)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wanxiang", type=Path, required=True, help="Official checkout root")
    parser.add_argument("--out", type=Path, required=True, help="A new directory outside the checkout")
    parser.add_argument("--inner", action="store_true", help="Recompute fixed proposal scores, no optimization")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9), help="Inner replay workers")
    args = parser.parse_args()
    start = time.monotonic()
    root, out = args.wanxiang.resolve(), args.out.resolve()
    source = root / "packages/energy-expert"
    if out.is_relative_to(root):
        raise ValueError("Choose an output directory outside Wanxiang")
    for rel, expected in CFG["sha256_lf"].items():
        if sha256((source / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Unexpected {rel}. Use official revision " + CFG["official_commit"])
    csv_file = source / "dataset/PVOD/station00.csv"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(out / "mpl"),
                      NUMBA_CACHE_DIR=str(out / "numba"), OMP_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    sys.addaudithook(offline)
    sys.path[:0] = [str(HERE), str(source), str(source / "examples")]
    from pvod_split_pipeline import load_station
    import eneygyexpert
    import numpy as np
    import pandas as pd
    from analysis import analyze, diagnose
    if not Path(eneygyexpert.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Unexpected module location")
    frame = load_station(str(csv_file)).assign(unique_id="PVOD")
    if len(frame) != 15802 or frame.loc[frame.ds == "2019-01-01 01:15", "y"].item() != 0.639844:
        raise ValueError("Unexpected grid or duplicate handling. Check Python and package versions.")
    started = datetime.now().astimezone().isoformat()
    seeds = [CFG["primary_seed"], *CFG["sensitivity_seeds"]]
    if args.inner:
        train = frame.loc[:, ["unique_id", "ds", "y"]].iloc[:9481].copy()
        jobs = [(name, seed, k, train) for name, seed in [(RIDGE, None)] + [(RF, s) for s in seeds]
                for k in range(CFG["num_samples"])]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            scores = list(pool.map(inner_score, jobs))
        save(out / "inner.json", scores)
        for score in scores:
            print(score["name"], score["seed"], score["trial"], score["mean_mae"], flush=True)
    run(frame, 1, None, out / "q1")
    runs = [out / f"q2_{s}" for s in seeds]
    for seed, path in zip(seeds, runs):
        run(frame, 2, seed, path)
    summary = analyze(runs, runs[0] / "analysis", csv_file, CFG)
    diagnose(runs[0], csv_file, CFG)
    save(out / "replay.json", dict(
        started=started, seconds=time.monotonic() - start, python=sys.version, numpy=np.__version__,
        pandas=pd.__version__, source_sha256_lf_verified=True,
        station00_sha256=sha256(csv_file.read_bytes()).hexdigest(), inner=args.inner,
        search=False, selected_trial=CFG["selected_trial"], config_sha256=sha256((HERE / "fixed.json").read_bytes()).hexdigest(),
        threshold=summary["threshold"], worst_start=summary["start"], worst_end=summary["end"]))
    print("Replay complete", round(time.monotonic() - start, 2), "s", flush=True)


if __name__ == "__main__":
    main()
