"""Isolated prediction worker. Only reads the training prefix, case inputs and fixed code."""
from pathlib import Path
import json
import hashlib
import sys
import os
import time

CODE = Path(__file__).resolve().parent
sys.path.insert(0,str(CODE))
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k] = "1"


def offline(event, args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        raise PermissionError(event)
    if event=="open" and isinstance(args[0], (str,bytes)):
        name = Path(os.fsdecode(args[0])).name.lower()
        if name in {"truth.csv","summary.csv","predictions.csv"} and "r" in (args[1] or ""):
            raise PermissionError(name)


sys.addaudithook(offline)
import numpy as np
import pandas as pd
from baseline import load_driver
import match
import smooth
import duo
import controls


def fingerprint(value):
    h = hashlib.sha256()

    def feed(x):
        if isinstance(x, dict):
            for key,item in x.items():
                feed(key)
                feed(item)
        elif isinstance(x, (tuple,list)):
            for item in x:
                feed(item)
        elif isinstance(x, np.ndarray):
            h.update(x.tobytes())
        elif isinstance(x, smooth.cKDTree):
            feed((x.data,x.indices,x.mins,x.maxes))
        elif isinstance(x, duo.lgb.Booster):
            h.update(x.model_to_string().encode())
        else:
            h.update(repr(x).encode())
    feed(value)
    return h.hexdigest()


def main(inp, out, period, student):
    run = load_driver(student, out)
    t0 = time.perf_counter()
    plan = json.loads((CODE/"validation.json").read_text(encoding="utf8"))
    assert tuple(plan["tree_seeds"])==duo.SEEDS
    train, history, forecast = (run.load(inp/(n+".csv")) for n in ("train","history","forecast"))
    visible = ["site","time","capacity_mw","nwp_ghi","nwp_temp"]
    cases = []
    for cid,f in forecast.groupby("case_id"):
        f = f.drop(columns="case_id")
        h = history[history.case_id==cid].drop(columns="case_id")
        assert list(f)==visible and len(h)==672 and len(f)==96
        assert h.site.nunique()==f.site.nunique()==1 and h.site.iloc[0]==f.site.iloc[0]
        assert train.time.max()<h.time.min() and h.time.max()<f.time.min()
        assert pd.DatetimeIndex(pd.concat([h.time,f.time])).equals(pd.date_range(h.time.iloc[0],periods=768,freq="15min"))
        cases.append((cid,h,f))
    naive = run.replay(train,cases,True).rename(columns={"prediction_mw":"SeasonalNaive"})
    ridge = run.replay(train,cases)
    pd.testing.assert_frame_equal(naive[["case_id","time"]],ridge[["case_id","time"]])
    naive["solution"] = ridge.prediction_mw
    naive.to_csv(out/"baseline.csv",index=False,mode="x")
    elapsed = {"baseline": time.perf_counter()-t0}
    models = {}
    saved = train.copy()
    methods = {"C_match1":match,"C_smooth":smooth,"E_duo":duo}
    for key, module in methods.items():
        start = time.perf_counter()
        models[key] = module.fit(train)
        elapsed[key] = time.perf_counter()-start
        pd.testing.assert_frame_equal(train,saved,check_exact=True)
    compare = period in ("sealed","development")
    if compare:
        bundle = controls.fit(train,models["C_match1"])
        nohist = duo.fit_tree(train,"nohist")
    hashes = {k:fingerprint(v) for k,v in models.items()}
    rows, stress = [], []
    timing = {k:0. for k in methods}

    def predict(h,f,measure=False):
        result = {}
        for key,module in methods.items():
            tick = time.perf_counter()
            p = module.predict(models[key],h,f)
            if measure:
                timing[key] += time.perf_counter()-tick
            assert p.shape==(96,) and np.isfinite(p).all() and ((0<=p)&(p<=f.capacity_mw.to_numpy())).all()
            result[key] = p
        return result

    original = {}
    for cid,h,f in cases:
        before_h, before_f = h.copy(), f.copy()
        preds = predict(h,f,True)
        original[cid] = {k:v.copy() for k,v in preds.items()}
        tree, separate = duo.tree_values(models["E_duo"][1],h,f)
        preds["D_tree"] = tree
        np.testing.assert_allclose((tree+preds["C_smooth"])/2,preds["E_duo"],rtol=0,atol=1e-12)
        if compare:
            preds.update(controls.predict(bundle,models["C_match1"],h,f))
            preds["D_nohist"] = duo.tree_values(nohist,h,f,"nohist")[0]
            preds.update({f"D_tree_s{s}":value for s,value in zip(duo.SEEDS,separate)})
            assert set(preds)==set(plan["candidates"]+plan["controls"])
        rows.append(f[["time"]].assign(case_id=cid,**preds))
        if period=="sealed":
            for name,(part,col,mult,shift) in plan["stress"].items():
                h2, f2 = h.copy(), f.copy()
                x = h2 if part=="history" else f2
                ix = x.index[-96:]
                x.loc[ix,col] = x.loc[ix,col].astype(float)*mult+shift
                outputs = predict(h2,f2)
                stress.append(f[["time"]].assign(case_id=cid,scenario=name,**outputs))
                if part=="history":
                    np.testing.assert_array_equal(outputs["C_smooth"],preds["C_smooth"])
        pd.testing.assert_frame_equal(h,before_h,check_exact=True)
        pd.testing.assert_frame_equal(f,before_f,check_exact=True)
    for cid,h,f in reversed(cases):
        for k,v in predict(h.copy(),f.copy()).items():
            np.testing.assert_array_equal(v,original[cid][k])
    assert hashes=={k:fingerprint(v) for k,v in models.items()}
    scores = naive.merge(pd.concat(rows),on=["case_id","time"],validate="one_to_one")
    assert len(scores)==len(forecast)
    scores.to_csv(out/"predictions.csv",index=False,mode="x")
    if stress:
        pd.concat(stress).to_csv(out/"stress.csv",index=False,mode="x")
    report = dict(status="PASS",cases=len(cases),train_end=str(train.time.max()),fit_seconds=elapsed,
                  prediction_seconds=timing,total_seconds=time.perf_counter()-t0,reverse_repeat=True,
                  inputs_unchanged=True,fingerprints=hashes,threads=1,forecast_fields=visible)
    with (out/"worker.json").open("x",encoding="utf8") as fp:
        json.dump(report,fp,indent=2)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3], Path(sys.argv[4]))
