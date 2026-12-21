"""Training and inference shared by development and the candidate solution."""
import time
import numpy as np
import pandas as pd
import solar
import weather_states
import path_models

MODULES = (solar,weather_states,path_models)
METHODS = tuple(k for m in MODULES for k in m.METHODS)
PANEL = ("A_phys","C_shape","B_week3","D_tree")
ELIGIBLE = ("A_linear","A_piece","A_temp","A_phys","A_history",
            "C_const","C_mean","C_median","C_local","C_shape","C_smooth","C_context",
            "B_week2","B_week3","B_week4","D_linear","D_tree","D_mlp")
ENSEMBLE = ("Nested","E_equal","E_fit","E_gate")
VISIBLE = ["site","time","capacity_mw","nwp_ghi","nwp_temp"]


def fit_base(train):
    models,elapsed = {},{}
    for module in MODULES:
        start = time.monotonic()
        models[module.__name__] = module.fit(train)
        elapsed[module.__name__] = time.monotonic()-start
    return models,elapsed


def predict_base(models,h,f):
    raw,cal = solar.evaluate(models["solar"],h,f)
    for module in MODULES[1:]:
        raw.update(module.predict(models[module.__name__],h,f))
    cap = float(f.capacity_mw.iloc[0])
    if set(raw)!=set(METHODS) or any(v.shape!=(96,) or not np.isfinite(v).all() for v in raw.values()):
        raise ValueError("Bad output")
    out = {key:np.clip(raw[key],0,cap) for key in METHODS}
    count = {k:int(((v<0)|(v>cap)).sum()) for k,v in raw.items()}
    return out,cal,count


def variability(f):
    g = f.nwp_ghi.to_numpy()
    return float(np.abs(np.diff(g,n=2)).sum()/max(g.sum(),1))


def combine(values,policy,forecast):
    x = np.column_stack([values[m] for m in PANEL])
    group = int(variability(forecast)>policy["threshold"])
    return dict(Nested=values[policy["winner"]],E_equal=x.mean(axis=1),
                E_fit=x@policy["fixed"],E_gate=x@policy["groups"][group])


def cases(frame,start,n_blocks):
    for site,df in frame.groupby("site"):
        for i in range(n_blocks):
            a = start+pd.Timedelta(days=8*i)
            b = a+pd.Timedelta(days=8)
            piece = df.loc[(df.time>=a)&(df.time<b)]
            if not pd.DatetimeIndex(piece.time).equals(pd.date_range(a,periods=768,freq="15min")):
                raise ValueError("History or target grid")
            h = piece.iloc[:672].copy()
            f = piece.iloc[672:][VISIBLE].copy()
            truth = piece.iloc[672:][["site","time","capacity_mw","power_mw"]].copy()
            yield h,f,truth


def inner_splits(train):
    stop = train.time.max().normalize()+pd.Timedelta(days=1)
    for j in range(1,4):
        start = stop-pd.Timedelta(days=(4-j)*24)
        end = start+pd.Timedelta(days=24)
        yield j,train[train.time<start],start,train[(train.time>=start)&(train.time<end)]
