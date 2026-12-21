"""Exploratory robustness diagnostics and independent resampling checks. No power model."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import json
import sys
import os
import time

for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from scipy.special import logsumexp


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=1e-10)


def counts(n,gen,plan):
    for length in plan["block_days"]:
        draws = plan["reps"]
        offsets = gen.integers(n,size=(draws,(n+length-1)//length))
        w = np.zeros((draws,n))
        for t in range(n):
            w[np.arange(draws),(offsets[:,t//length]+t%length)%n] += 1
        yield length,w


def ci(w, values):
    return np.percentile((w@values)/w.sum(axis=1),[2.5,97.5])


def perm_check(daily, observed, cfg):
    n = cfg["permutations"]
    gen = np.random.default_rng(cfg["permutation_seed"])
    x = daily.pivot(index="date",columns="site",values=cfg["serial_primary"])
    month = x.index.month
    x = x-x.groupby(month).transform("mean")
    perms = np.column_stack([gen.random((n,(month==j).sum())).argsort(axis=1)+(month<j).sum()
                             for j in range(1,7)])
    joins = np.flatnonzero(month[1:]==month[:-1])
    ps = {}
    for key in x:
        v = x[key].to_numpy()
        a,b = v[perms[:,joins]],v[perms[:,joins+1]]
        num = (a*b).mean(axis=1)-a.mean(axis=1)*b.mean(axis=1)
        z = num/(a.std(axis=1)*b.std(axis=1))
        obs = np.corrcoef(v[joins],v[joins+1])[0,1]
        ps[key] = (1+(np.abs(z-z.mean())>=abs(obs-z.mean())).sum())/(n+1)
    adj = 0.
    table = observed.query("lag==1").set_index(["variable","site"])
    for j,(key,p) in enumerate(sorted(ps.items(),key=lambda item:item[1])):
        adj = max(adj,min(1.,p*(len(ps)-j)))
        close(table.loc[key,["p","p_holm"]].to_numpy(float), [p,adj])


def main(r):
    tick = time.monotonic()
    started = datetime.now().astimezone().isoformat(timespec="seconds")
    cfg = json.loads((r/"plan.json").read_text(encoding="utf-8"))
    for sub in ["stats","latent"]:
        for name,h in json.loads((r/sub/"manifest.json").read_text())["files"].items():
            if sha(r/sub/name)!=h:
                raise ValueError(name)
    if sha(r/"prefix.csv")!=json.loads((r/"stats/manifest.json").read_text(encoding="utf8"))["prefix_sha256"]:
        raise ValueError("Prefix changed")
    daily = pd.read_csv(r/"stats/daily.csv",parse_dates=["date"],float_precision="round_trip")
    frame = pd.read_csv(r/"prefix.csv",parse_dates=["time"],float_precision="round_trip")
    intervals = pd.read_csv(r/"stats/intervals.csv")
    scores = pd.read_csv(r/"latent/density.csv")
    summary = pd.read_csv(r/"latent/summary.csv")
    starts = pd.read_csv(r/"latent/starts.csv")
    param = json.loads((r/"latent/parameters.json").read_text())
    perm_check(daily,pd.read_csv(r/"stats/serial.csv"),cfg)
    plan = cfg["bootstrap"]
    blocks = dict(counts(181,np.random.default_rng(plan["seed"]),plan))
    short = dict(counts(61,np.random.default_rng(plan["seed"]),plan))
    for row in intervals.itertuples():
        vals = daily[daily.site==row.site][row.variable]
        close(ci(blocks[row.block],vals.to_numpy()),[row.lo,row.hi])
    order, details, calibration = [],[],[]
    for spec in param:
        site,k = spec["site"],spec["k"]
        pick = lambda d:d[(d.site==site)&(d.k==k)]
        m = pick(summary).iloc[0]
        roll = pick(scores)
        attempts = pick(starts)
        for seed,ok,metric in [("seed","eligible","loglik"),("gmm_seed","gmm_eligible","gmm_loglik")]:
            valid = attempts[attempts[ok]]
            if spec[seed] != valid.loc[valid[metric].idxmax(),"seed"] or spec[seed]!=m[seed]:
                raise ValueError("Training selection")
        for length,w in short.items():
            suffix = "" if length==7 else str(length)
            close(ci(w,roll.gain),[m["lo"+suffix],m["hi"+suffix]])
        close(ci(short[7],roll.vs_gmm),[m.gm_lo,m.gm_hi])
        if k!=cfg["latent"]["primary_k"]:
            continue
        d = daily[daily.site==site]
        v = (d[cfg["latent"]["features"]].to_numpy()-spec["mean"])/spec["sd"]
        logb = np.column_stack([multivariate_normal.logpdf(v,mu,np.diag(variance))
                                for mu,variance in zip(spec["mu"],spec["var"])])
        output = []
        for t in range(120,181):
            def score(history):
                q = np.array(spec["prior"])
                for j in history:
                    a = logb[j]+np.log(q)
                    q = np.exp(a-logsumexp(a))@spec["P"]
                return logsumexp(logb[t]+np.log(q))
            natural = score(range(t-7,t))
            close(natural,roll.iloc[t-120].hmm)
            backward = score(range(t-1,t-8,-1))
            short_history = score([t-1])
            output.append((natural-backward,natural-short_history))
        for name,delta in zip(("reverse","last_day_only"),np.array(output).T):
            lo,hi = ci(short[7],delta)
            order.append([site,name,delta.mean(),lo,hi])
    for site,df in frame.groupby("site"):
        zero = df.nwp_ghi.eq(0)
        core = df[df.time.dt.hour.between(8,15)].copy()
        core["cf"] = core.power_mw/core.capacity_mw
        core["error"] = core.nwp_ghi-core.lmd_ghi
        # Compare within irradiance bands and calendar months; descriptive, never used in fit/predict.
        slopes = {}
        for width in [25,50]:
            g = core[core.lmd_ghi.between(200,800,inclusive="left")].copy()
            g["ratio"] = 1000*g.cf/g.lmd_ghi
            by = [g.time.dt.month, (g.lmd_ghi//width).astype(int),g.time.dt.hour]
            demeaned = g[["lmd_temp","ratio"]]-g.groupby(by)[["lmd_temp","ratio"]].transform("mean")
            x,y = demeaned.to_numpy().T
            slopes[f"ratio_slope_{width}"] = (x@y)/(x@x)
            slopes[f"ratio_corr_{width}"] = np.corrcoef(x,y)[0,1]
        details.append(dict(site=site,forecast_zero=int(zero.sum()),
              positive_at_forecast_zero=int(df.power_mw[zero].gt(0).sum()),
              thermal_n=len(g),**slopes))
        for lo,hi in [(50,200),(200,400),(400,600),(600,800),(800,1000)]:
            selected = core.nwp_ghi.between(lo,hi,inclusive="left")
            by_day = core.error.where(selected).groupby(core.time.dt.normalize()).agg(["sum","count"])
            totals,ns = by_day.to_numpy().T
            w = blocks[7]
            denominator = w@ns
            draws = (w@totals)[denominator>0]/denominator[denominator>0]
            bounds = np.percentile(draws,[2.5,97.5])
            calibration.append([site,lo,hi,int(ns.sum()),int((ns>0).sum()),totals.sum()/ns.sum(),
                                *bounds,len(denominator)-len(draws)])
    out = r/"diagnostics"
    out.mkdir()
    frames = dict(history=pd.DataFrame(order,columns=["site","control","delta","lo","hi"]),
                  thermal=pd.DataFrame(details),
                  calibration=pd.DataFrame(calibration,columns=["site","from","to","n","days","bias","lo","hi","skipped"]))
    for key,table in frames.items():
        table.to_csv(out/(key+".csv"),index=False)
        print(table.round(5).to_string(index=False))
    record = dict(status="PASS",started=started,seconds=round(time.monotonic()-tick,3),script_sha256=sha(Path(__file__)),
        posthoc=True,permutation_tests=12,intervals_recomputed=len(intervals)+4*len(summary),
        files={p.name:sha(p) for p in out.iterdir()})
    (out/"manifest.json").write_text(json.dumps(record,indent=2),encoding="utf-8")


if __name__=="__main__":
    main(Path(sys.argv[1]))
