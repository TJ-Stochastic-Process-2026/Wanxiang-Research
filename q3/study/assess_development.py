import numpy as np
import pandas as pd

def main(r,df,plan):
    methods = df.columns[6:]
    err = df[methods].sub(df.power_mw,axis=0).div(df.capacity_mw,axis=0)*100
    daily = err.abs().groupby([df.fold,df.time.dt.date.rename("date")]).mean()
    station = err.abs().groupby(df.site).mean()
    bysite = err.abs().groupby([df.fold,df.time.dt.date.rename("date"),df.site]).mean()
    fold = daily.groupby(level="fold").mean()
    summary = daily.mean().rename("macro").to_frame().join(station.T).join(fold.T.add_prefix("fold"))
    summary["vs_solution"] = summary.macro-summary.loc["solution","macro"]
    summary["date_wins"] = daily.lt(daily.solution,axis=0).sum()
    summary["fold_wins"] = fold.lt(fold.solution,axis=0).sum()
    summary["site_wins"] = station.lt(station.solution,axis=0).sum()
    summary["bias_pp"] = err.mean()
    summary["median_day"] = daily.median()
    summary["worst_day"] = daily.max()
    summary = summary.sort_values("macro")
    np.testing.assert_allclose(summary.macro, station.mean().reindex(summary.index),atol=1e-12,rtol=0)
    paired = [(m,"solution") for m in methods if m!="solution"] + [
        ("A_piece","A_linear"),("A_temp","A_piece"),("A_history","A_phys"),
        ("C_const","A_phys"),("C_mean","C_const"),("C_median","C_const"),
        ("C_local","C_median"),("C_smooth","C_median"),("C_smooth","D_tree"),
        ("C_match1","C_smooth"),("C_match1","C_match0"),("C_match7","C_match1"),
        ("C_match1","D_tree"),("C_match1","E_duo"),("C_match1","SeasonalNaive"),
        ("D_tree","D_linear"),("D_tree","D_nohist"),("D_tree","D_notemp"),
        ("D_mlp","D_linear"),("D_tree","D_mlp"),("E_fit","E_equal"),("E_gate","E_fit"),
        ("E_gate","C_shape"),("E_duo","C_smooth"),("E_duo_cv","E_duo")]
    for k in [2,3,4]:
        paired.extend([(f"B_week{k}",base) for base in ("B_null",f"B_iid{k}",f"B_day{k}")])
    rng = np.random.default_rng(plan["seed"])
    length = plan["date_block"]
    idx = rng.integers(12,size=(plan["replicates"],12//length))
    idx = ((idx[:,:,None]+np.arange(length))%12).reshape(-1,12)
    contrasts = []
    for candidate,ref in paired:
        d = (daily[candidate]-daily[ref]).to_numpy()
        lo,hi = np.quantile(d[idx].mean(axis=1),[.025,.975])
        omit = (d.sum()-d)/11
        contrasts.append(dict(candidate=candidate,reference=ref,delta=d.mean(),lo=lo,hi=hi,
            leave_min=omit.min(),leave_max=omit.max(),days=int((d<0).sum()),
            folds=int((d.reshape(3,4).mean(axis=1)<0).sum()),sites=int((station[candidate]<station[ref]).sum())))
    out = r/"analysis"
    out.mkdir()
    for name,table in [("summary",summary.rename_axis("model").reset_index()),
                       ("daily",daily.reset_index()),("cases",bysite.reset_index()),
                       ("contrasts",pd.DataFrame(contrasts))]:
        table.to_csv(out/(name+".csv"),index=False)
