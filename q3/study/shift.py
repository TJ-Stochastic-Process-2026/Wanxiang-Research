import pandas as pd
import numpy as np

NAMES = ["solution","C_match1","C_smooth","E_duo"]


def csv(p):
    return pd.read_csv(p,float_precision="round_trip")


def diagnostics(d):
    frame = csv(d/"truth.csv")
    for other in [csv(d/"input/forecast.csv")[["case_id","time","nwp_ghi","nwp_temp"]],csv(d/"predictions.csv")]:
        frame = frame.merge(other,on=["case_id","time"],validate="one_to_one")
    frame["date"] = frame.time.str[:10]
    frame["ghi_diff"] = frame.nwp_ghi-frame.lmd_ghi
    frame["ghi_abs"] = frame.ghi_diff.abs()
    rows = []
    for (date,site),z in frame.groupby(["date","site"]):
        assert len(z)==96
        stats = dict(period=d.name,date=date,site=site,ghi_bias=z.ghi_diff.mean(),ghi_mae=z.ghi_abs.mean(),
                     predicted_kwh_m2=z.nwp_ghi.sum()/4000,observed_kwh_m2=z.lmd_ghi.sum()/4000,
                     observed_mwh=z.power_mw.sum()/4)
        for m in NAMES:
            v = (z[m]-z.power_mw)/z.capacity_mw*100
            stats.update({m:v.abs().mean(),m+"_bias":v.mean(),m+"_mwh":z[m].sum()/4})
        rows.append(stats)
    detail = pd.DataFrame(rows)
    daily = detail.groupby(["period","date"]).mean(numeric_only=True).reset_index()
    np.testing.assert_allclose(daily[NAMES],csv(d/"daily.csv")[NAMES],atol=1e-10,rtol=0)
    return detail,daily


def main(r):
    dest = r/"risk"
    data = [diagnostics(r/key) for key in ["sealed","official"]]
    cases = pd.concat([x[0] for x in data],ignore_index=True)
    dev = r/"development/analysis"
    fields = ["period","date",*NAMES]
    dates = pd.concat([csv(dev/"daily.csv").assign(period="development")[fields],
                       *[x[1][fields] for x in data]],ignore_index=True)
    assert dates.date.nunique()==len(dates)==23
    for m in NAMES[1:]:
        diff = dates[m]-dates.solution
        dates[m+"_minus_original"]=diff
        pooled = diff.groupby(dates.period)
        dates[m+"_omit_date"]=(pooled.transform("sum")-diff)/(pooled.transform("size")-1)
    dest.mkdir()
    dates.to_csv(dest/"periods.csv",index=False)
    cases.to_csv(dest/"weather_cases.csv",index=False)
    cases.groupby("period").mean(numeric_only=True).to_csv(dest/"period_means.csv")
