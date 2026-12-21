"""Descriptive statistics on the explicitly isolated 181-day prefix. No power fitting."""
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, name):
    if not ok:
        raise ValueError(name)


def corr(a,b):
    return np.corrcoef(np.ravel(a),np.ravel(b))[0,1]


def serial_table(daily, cfg):
    # Preserve all within-day observations. Permute entire synchronized dates within each month.
    rng = np.random.default_rng(cfg["permutation_seed"])
    months = pd.DatetimeIndex(daily[daily.site=="A"].date).month.to_numpy()
    n = cfg["permutations"]
    groups = [np.flatnonzero(months==m) for m in np.unique(months)]
    idx = np.hstack([ix[rng.random((n,len(ix))).argsort(axis=1)] for ix in groups])
    table = []
    for site, day in daily.groupby("site"):
        for variable in cfg["serial_primary"]:
            x = day[variable].to_numpy()
            z = x - day.groupby(months)[variable].transform("mean").to_numpy()
            for k in cfg["lags"]:
                valid = months[k:]==months[:-k]
                coeff = corr(z[:-k][valid],z[k:][valid])
                row = dict(site=site,variable=variable,lag=k,raw_r=corr(x[:-k],x[k:]),
                           within_r=coeff,pairs=int(valid.sum()))
                if k==1:
                    a,b = z[idx[:,:-1][:,valid]],z[idx[:,1:][:,valid]]
                    a -= a.mean(axis=1,keepdims=True)
                    b -= b.mean(axis=1,keepdims=True)
                    null = (a*b).sum(axis=1)/np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1))
                    center = null.mean()
                    row.update(null_mean=center,
                               p=(1+np.sum(abs(null-center)>=abs(coeff-center)))/(n+1))
                table.append(row)
    frame = pd.DataFrame(table)
    p = frame.p.dropna().sort_values()
    frame["p_holm"] = (p*np.arange(len(p),0,-1)).cummax().clip(upper=1)
    return frame


def bias_intervals(daily, plan):
    # Shared time blocks keep paired sites aligned. No standard error based on 15-minute iid points.
    rng = np.random.default_rng(plan["seed"])
    out = []
    for length in plan["block_days"]:
        n = daily.date.nunique()
        starts = rng.integers(n,size=(plan["reps"],(n+length-1)//length))
        indices = ((starts[:,:,None]+np.arange(length))%n).reshape(len(starts),-1)[:,:n]
        for site,part in daily.groupby("site"):
            for v in ("ghi_bias","temp_bias","yield_h"):
                x = part[v].to_numpy()
                lo,hi = np.quantile(x[indices].mean(axis=1),[.025,.975])
                out.append([site,length,v,x.mean(),lo,hi])
    return pd.DataFrame(out,columns=["site","block","variable","mean","lo","hi"])


def main(r):
    start = datetime.now().astimezone()
    tick = time.monotonic()
    cfg = json.loads((r/"plan.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(r/"prefix.csv",parse_dates=["time"],float_precision="round_trip")
    require(len(frame)==52128 and frame.time.max()==pd.Timestamp("2025-06-30 23:45"),"Study boundary")
    grid = pd.date_range(cfg["start"],periods=181*96,freq="15min")
    hour = slice(*(i*4 for i in cfg["fixed_hours"]))
    records,sites,profiles,bins,acf,assoc = [],[],[],[],[],[]
    edges = cfg["ghi_bin_edges"]
    for s in cfg["sites"]:
        part = frame[frame.site==s]
        require(pd.DatetimeIndex(part.time).equals(grid) and part.capacity_mw.nunique()==1, "Time")
        def data(key):
            return part[key].to_numpy().reshape(181,96)
        cap = part.capacity_mw.iloc[0]
        cf = data("power_mw")/cap
        g = data("lmd_ghi")
        temp = data("lmd_temp")
        fg = data("nwp_ghi")
        ft = data("nwp_temp")
        a = g[:,hour]
        e,t = (fg-g)[:,hour],(ft-temp)[:,hour]
        dates = grid[::96]
        day = pd.DataFrame(dict(site=s,date=dates,yield_h=cf.sum(axis=1)/4,ghi_kwh=g.sum(axis=1)/4000,
            log_level=np.log1p(a.mean(axis=1)),
            variability=abs(np.diff(a,axis=1)).sum(axis=1)/np.maximum(a.sum(axis=1),1),
            ghi_bias=e.mean(axis=1),ghi_mae=abs(e).mean(axis=1),
            temp_bias=t.mean(axis=1),temp_mae=abs(t).mean(axis=1),
            peak_cf=cf.max(axis=1),ramp95=np.quantile(abs(np.diff(cf,axis=1)),.95,axis=1),
            forecast_kwh=fg.sum(axis=1)/4000,mean_temp=temp[:,hour].mean(axis=1),
            forecast_temp=ft[:,hour].mean(axis=1)))
        records.append(day)
        zero = g==0
        sites.append(dict(site=s,capacity_mw=cap,mean_cf=cf.mean(),max_cf=cf.max(),
            mean_yield_h=day.yield_h.mean(),corr_power_ghi=corr(cf,g),corr_core=corr(cf[:,hour],a),
            day_energy_r=corr(day.yield_h,day.ghi_kwh),peak_slot=int(np.argmax(cf.mean(axis=0))),
            zero_ghi_n=zero.sum(),zero_ghi_pos_power=int((cf[zero]>0).sum()),
            at_capacity=int((cf==1).sum()),ramp95=day.ramp95.median(),
            ghi_bias=e.mean(),ghi_mae=abs(e).mean(),ghi_rmse=np.sqrt((e**2).mean()),
            temp_bias=t.mean(),temp_mae=abs(t).mean(),temp_rmse=np.sqrt((t**2).mean()),
            bias_cross_r=corr(day.ghi_bias,day.temp_bias),
            ghi_mae_all=abs(fg-g).mean(),temp_mae_all=abs(ft-temp).mean(),
            ghi_mae_by_variability_r=corr(day.variability,day.ghi_mae)))
        profiles.append(pd.DataFrame(dict(site=s,slot=np.arange(96),time=grid[:96].strftime("%H:%M"),
             cf_mean=cf.mean(axis=0),cf_q10=np.quantile(cf,.1,axis=0),
             cf_q90=np.quantile(cf,.9,axis=0),ghi_mean=g.mean(axis=0),nwp_mean=fg.mean(axis=0),
             ghi_bias=(fg-g).mean(axis=0),ghi_mae=abs(fg-g).mean(axis=0),
             temp_bias=(ft-temp).mean(axis=0),temp_mae=abs(ft-temp).mean(axis=0))))
        for label,values in [("nwp_ghi",fg[:,hour]),("lmd_ghi",a)]:
            for left,right in zip(edges,edges[1:]):
                mask = (values>=left)&(values<right)
                if mask.any():
                    bins.append(dict(site=s,by=label,lo=left,hi=right,n=mask.sum(),
                        days=mask.any(axis=1).sum(),mean_cf=cf[:,hour][mask].mean(),
                        mean_ghi=a[mask].mean(),mean_forecast=fg[:,hour][mask].mean(),
                        ghi_bias=e[mask].mean(),ghi_mae=abs(e[mask]).mean(),
                        ghi_q10=np.quantile(e[mask],.10),ghi_q90=np.quantile(e[mask],.90),
                        temp_mae=abs(t[mask]).mean()))
        # Within-month slot centering is retrospective only; never used to create prediction inputs.
        for label,values in [("cf",cf),("ghi_error",fg-g),("temp_error",ft-temp)]:
            center = pd.DataFrame(values).groupby(dates.month).transform("mean").to_numpy()
            x,y = values.ravel(),(values-center).ravel()
            for k in (1,4,12,48,96,192,672):
                acf.append([s,label,k,corr(x[:-k],x[k:]),corr(y[:-k],y[k:])])

    daily = pd.concat(records,ignore_index=True)
    monthly = daily.groupby(["site",daily.date.dt.month.rename("month")]).mean(numeric_only=True).reset_index()
    for variable in ["yield_h","ghi_bias","temp_bias","variability"]:
        panel = daily.pivot(index="date",columns="site",values=variable)
        demean = panel-panel.groupby(panel.index.month).transform("mean")
        for left,right in [("A","B"),("A","C"),("B","C")]:
            assoc.append([variable,left,right,panel[left].corr(panel[right]),demean[left].corr(demean[right])])
    outputs = dict(daily=daily,sites=pd.DataFrame(sites),monthly=monthly,
        profiles=pd.concat(profiles),bins=pd.DataFrame(bins),
        serial=serial_table(daily,cfg),intervals=bias_intervals(daily,cfg["bootstrap"]),
        acf=pd.DataFrame(acf,columns=["site","variable","lag","raw_r","centered_r"]),
        paired_sites=pd.DataFrame(assoc,columns=["variable","left","right","raw_r","centered_r"]))
    out = r/"stats"
    out.mkdir()
    for name,table in outputs.items():
        table.to_csv(out/f"{name}.csv",index=False)
    report = dict(started=start.isoformat(timespec="seconds"),seconds=round(time.monotonic()-tick,3),
        script_sha256=digest(Path(__file__)),prefix_sha256=digest(r/"prefix.csv"),
        files={p.name:digest(p) for p in out.glob("*.csv")})
    (out/"manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
