"""Frozen descriptive checks. Never imports predictors or writes a second decision."""
import sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

KEY = ["case_id","time"]
def score(d,truth,n):
    p = pd.read_csv(d/"predictions.csv",float_precision="round_trip")
    t = truth[KEY+["site","power_mw","capacity_mw"]].copy()
    pd.testing.assert_frame_equal(p[KEY],t[KEY])
    assert len(p)==n*3*96 and not p.duplicated(KEY).any()
    methods = list(p.columns[2:])
    assert np.isfinite(p[methods].to_numpy()).all()
    cap = t.capacity_mw.astype(float)
    assert p[methods].ge(0).all().all() and p[methods].le(cap,axis=0).all().all()
    errors = p[methods].sub(t.power_mw.astype(float),axis=0).div(cap,axis=0)*100
    date = t.time.str[:10].rename("date")
    cells = errors.abs().groupby([date,t.site]).mean()
    assert cells.shape==(3*n,len(methods))
    daily = cells.groupby(level=0).mean()
    summary = cells.groupby(level=1).mean().T
    summary["macro"] = summary.mean(axis=1)
    summary["vs_solution"] = summary.macro-summary.loc["solution","macro"]
    summary["vs_naive"] = summary.macro-summary.loc["SeasonalNaive","macro"]
    summary["better_dates"] = daily.lt(daily.solution,axis=0).sum()
    summary["better_cases"] = cells.lt(cells.solution,axis=0).sum()
    summary["bias"] = errors.mean()
    summary["worst_date_loss"] = daily.max()
    summary["worst_case_loss"] = cells.max()
    for k,x in [("summary",summary.rename_axis("model")),("cases",cells),("daily",daily)]:
        x.to_csv(d/(k+".csv"))
    return summary


def csv(path):
    return pd.read_csv(path,float_precision="round_trip")


def paired(plan,daily,cases):
    names = plan["candidates"]
    pairs = list(product(names,plan["baseline"]))+[tuple(pair) for pair in plan["ablations"]]
    opt = plan["bootstrap"]
    rng = np.random.default_rng(opt["seed"])
    n = len(daily)
    assert n==7
    results = []
    for length in opt["blocks"]:
        starts = rng.integers(n,size=(opt["draws"],(n+length-1)//length))
        indices = ((starts[:,:,None]+np.arange(length))%n).reshape(len(starts),-1)[:,:n]
        for a,b in pairs:
            diff = (daily[a]-daily[b]).to_numpy()
            omit = (diff.sum()-diff)/(n-1)
            site = (cases[a]-cases[b]).groupby(cases.site).mean()
            omit_s = (site.sum()-site)/2
            tail = (1-opt["level"])/2
            lo,hi = np.quantile(diff[indices].mean(axis=1),[tail,1-tail])
            results.append(dict(candidate=a,reference=b,block=length,delta=diff.mean(),lo=lo,hi=hi,
                wins=int((diff < -1e-10).sum()),ties=int((abs(diff)<=1e-10).sum()),sd=diff.std(ddof=1),
                omit_date_min=omit.min(),omit_date_max=omit.max(),omit_site_min=omit_s.min(),
                omit_site_max=omit_s.max(),**site.to_dict()))
    return pd.DataFrame(results)


def weather(frame,history,train,methods):
    # All-day irradiation difference between the day-ahead forecast and yesterday.
    # Thresholds by station use only the fit segment. No classification by future truth.
    bands = {}
    for site,data in train.groupby("site"):
        f = data.nwp_ghi.to_numpy().reshape(-1,96).sum(1)/4000
        g = data.lmd_ghi.to_numpy().reshape(-1,96).sum(1)/4000
        bands[site] = np.median(abs(f[1:]-g[:-1]))
    events, hours = [], []
    for cid,z in frame.groupby("case_id"):
        h = history[history.case_id==cid].iloc[-96:]
        cap = z.capacity_mw.iloc[0]
        last = h.lmd_ghi.sum()/4000
        forecast = z.nwp_ghi.sum()/4000
        site = z.site.iloc[0]
        common = dict(case_id=cid,date=z.time.iloc[0][:10],site=site,capacity=cap,previous_ghi=last,
                      forecast_ghi=forecast,actual_ghi=z.lmd_ghi.sum()/4000,
                      abs_change=abs(forecast-last),threshold=bands[site],
                      group="high" if abs(forecast-last)>bands[site] else "low",
                      obs_mwh=z.power_mw.sum()/4,obs_peak=z.power_mw.max())
        for key in methods:
            signed = 100*(z[key]-z.power_mw)/cap
            naive = 100*abs(z.solution-z.power_mw).mean()/cap
            worst = abs(signed).idxmax()
            events.append(dict(**common,model=key,nmae=abs(signed).mean(),delta=abs(signed).mean()-naive,
                bias=signed.mean(),pred_mwh=z[key].sum()/4,pred_peak=z[key].max(),worst_time=z.time.loc[worst],
                residual_mw=z[key].loc[worst]-z.power_mw.loc[worst]))
            for hh,t in z.groupby(z.time.str[11:13]):
                hours.append(dict(case_id=cid,model=key,hour=int(hh),mean_mw=(t[key]-t.power_mw).mean(),
                    error_contribution=100*abs(t[key]-t.power_mw).sum()/(96*cap),
                    delta_contribution=100*(abs(t[key]-t.power_mw)-abs(t.solution-t.power_mw)).sum()/(96*cap)))
    events = pd.DataFrame(events).sort_values(["date","site"])
    return events,pd.DataFrame(hours)


def main(r,plan):
    e = r/"sealed"
    summary = [csv(r/period/"summary.csv").assign(period=period) for period in plan["periods"]]
    prior = r/"development"
    macro = csv(e/"summary.csv").set_index("model").macro
    panel = plan["baseline"]+plan["candidates"]+["D_tree"]
    dev = csv(prior/"analysis/summary.csv").assign(period="development")
    cross = pd.concat([dev,*summary],ignore_index=True)
    cross = cross[cross.model.isin(panel)][["period","model","A","B","C","macro","vs_solution"]]
    cases = csv(e/"cases.csv")
    daily = csv(e/"daily.csv")
    contrasts = paired(plan,daily,cases)
    keys = ["case_id","time"]
    pred = csv(e/"predictions.csv")
    actual = csv(e/"truth.csv")
    weather_data = csv(e/"input/forecast.csv")[keys+["nwp_temp","nwp_ghi"]]
    frame = actual.merge(pred,on=keys,validate="one_to_one").merge(weather_data,on=keys,validate="one_to_one")
    assert len(frame)==2016
    events,hours = weather(frame,csv(e/"input/history.csv"),csv(e/"input/train.csv"),panel+["C_match0"])
    groups = events.groupby(["group","model"]).agg(cases=("case_id","size"),dates=("date","nunique"),
                      nmae=("nmae","mean"),vs_solution=("delta","mean")).reset_index()
    failures = []
    for m in plan["candidates"]:
        by = events[events.model==m]
        for col in ["delta","nmae"]:
            failures.append(dict(reason=col,**by.loc[by[col].idxmax()].to_dict()))
    stress = csv(e/"stress.csv")
    assert set(stress.scenario)==set(plan["stress"])
    impacts = []
    for name,z in stress.groupby("scenario"):
        z = z.reset_index(drop=True)
        pd.testing.assert_frame_equal(z[keys],pred[keys])
        for m in plan["candidates"]:
            y = z[m]
            assert (np.isfinite(y)&(y>=0)&(y<=actual.capacity_mw)).all()
            loss = 100*abs(y-actual.power_mw)/actual.capacity_mw
            shift = 100*abs(y-pred[m])/actual.capacity_mw
            site = loss.groupby(actual.site).mean()
            impacts.append(dict(scenario=name,model=m,macro=site.mean(),
                delta=site.mean()-macro[m],mean_change=shift.mean(),max_change=shift.max(),
                **site.to_dict()))
    zero = frame.nwp_ghi.eq(0)
    zero_diag = dict(zero_points=int(zero.sum()),positive_observed=int((frame.power_mw[zero]>0).sum()),
                     changed=int((abs(frame.C_free_zero-frame.C_match1)>1e-10).sum()))
    # Leave out a whole date or a station. This never updates the recommendation.
    omitted = []
    for k in ("site","date"):
        for val in sorted(cases[k].unique()):
            means = cases.loc[cases[k]!=val,plan["candidates"]+["solution"]].mean()
            omitted.append(dict(key=k,value=val,lowest=means.idxmin(),**means.to_dict()))
    out = r/"analysis"
    out.mkdir()
    for name,df in [("contrasts",contrasts),("sensitivity",pd.DataFrame(omitted)),("stress",pd.DataFrame(impacts)),
                    ("weather",events),("groups",groups),("hourly",hours),("failures",pd.DataFrame(failures)),
                    ("cross_period",cross)]:
        df.to_csv(out/(name+".csv"),index=False)
    zero_diag = pd.DataFrame([zero_diag])
    zero_diag.to_csv(out/"zero.csv",index=False)
