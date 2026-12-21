"""Single fit, independent queries. Only reads this fold's train/history/forecast and frozen plan."""
import os
import sys
import json
import hashlib
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as official
import match
import duo
import smooth
import analogs
import profile_trees

def digest(model):
    """Fingerprint effective fitted state, excluding transient inference caches."""
    s = hashlib.sha256()
    def add(a):
        if isinstance(a, dict):
            for k,v in a.items():
                add(k)
                add(v)
        elif isinstance(a,(list,tuple)):
            for v in a:
                add(v)
        elif isinstance(a,np.ndarray):
            s.update(str((a.shape,a.dtype)).encode())
            s.update(a.tobytes())
        elif isinstance(a,cKDTree):
            add(a.data)
            add(a.indices)
        elif isinstance(a,lightgbm.Booster):
            s.update(a.model_to_string().encode())
        else:
            s.update(repr(a).encode())
    add(model)
    return s.hexdigest()


def check(frames):
    return tuple(hashlib.sha256(pd.util.hash_pandas_object(d,index=True).values.tobytes()).digest()
                 for d in frames)


def main():
    tic = time.perf_counter()
    job = Path.cwd()
    cfg = json.loads((job/"protocol.json").read_text(encoding="utf8"))
    full = job.name.startswith('main_')
    train, prior, issued = (pd.read_csv(job/(k+".csv"),parse_dates=["time"],float_precision="round_trip")
                            for k in ("train","history","forecast"))
    assert list(issued.columns)==["case_id","site","time","capacity_mw","nwp_ghi","nwp_temp"]
    assert list(prior.columns)==["case_id",*train.columns]
    assert train.time.max()<prior.time.min()
    cases = []
    for cid, f in issued.groupby("case_id",sort=False):
        h = prior[prior.case_id==cid].drop(columns="case_id").reset_index(drop=True)
        f = f.drop(columns="case_id").reset_index(drop=True)
        assert len(h)==672 and len(f)==96 and f.time.iloc[0].hour==0
        assert len(set(h.site)|set(f.site))==1
        assert (pd.concat([h.time,f.time]).diff().iloc[1:]==pd.Timedelta(minutes=15)).all()
        cases.append((cid,h,f))
    meta = dict(started=datetime.now().astimezone().isoformat(),cases=len(cases),
                first=str(train.time.min()),last=str(train.time.max()),train_rows=len(train))
    frames = [train]+[df for _,h,f in cases for df in (h,f)]
    before = check(frames)
    # Keep the unmodified student implementation for both baselines.
    refs = [official.replay(train,cases,naive=b) for b in (True,False)]
    assert all(np.array_equal(ref.case_id.values,issued.case_id.values) for ref in refs)
    meta["baselines_seconds"] = time.perf_counter()-tic
    t = time.perf_counter()
    bundle = (smooth.fit(train), match.fit(train), duo.fit_tree(train),
              analogs.fit(train,cfg,full), profile_trees.fit(train))
    meta["fit_seconds"] = time.perf_counter()-t
    meta["model_hash"] = digest(bundle)
    meta["trees"] = {k:[bst.num_trees() for bst in bundle[-1][k].values()]
                     for k in ('full','nohist')}
    meta["curve"] = {s:v.tolist() for s,v in bundle[0][0].items()}
    meta["neighbor_pool"] = bundle[0][1].n
    t = time.perf_counter()
    rows, worst = [], 0.
    for i, (cid,h,f) in enumerate(cases):
        out = {name:ref.prediction_mw.to_numpy()[i*96:(i+1)*96] for name,ref in zip(cfg["core"][:2],refs)}
        a,m,d,new,tree = bundle
        out['C_smooth'] = smooth.predict(a,h,f)
        out['C_match1'] = match.predict(m,h,f)
        out['D_tree'] = duo.tree_values(d,h,f)[0]
        out['E_duo'] = (out['C_smooth']+out['D_tree'])/2
        tmp = analogs.predict(new,f,cfg,full)
        err = np.max(np.abs(out['C_smooth']-tmp.pop('replica')))
        assert err < 1e-10, (cid,err)
        worst = max(worst,err)
        out.update(tmp)
        out.update(profile_trees.predict(tree,h,f))
        for key in ("profile","nohist"):
            out["E_"+key] = (out["C_smooth"]+out["T_"+key])/2
        cap = f.capacity_mw.to_numpy()
        assert all(v.shape==(96,) and np.isfinite(v).all() and (v>=0).all() and (v<=cap).all()
                   for v in out.values())
        rows.append(pd.DataFrame(dict(case_id=cid,site=f.site,time=f.time,**out)))
    meta["predict_seconds"] = time.perf_counter()-t
    assert before==check(frames)
    assert digest(bundle)==meta['model_hash']
    result = pd.concat(rows,ignore_index=True)
    assert not result.isna().any().any()
    meta.update(replica_max_mw=float(worst),inputs_unchanged=True,models_unchanged=True,
                duration=time.perf_counter()-tic,finished=datetime.now().astimezone().isoformat())
    result.to_csv("out.csv",index=False,mode="x")
    (job/"run.json").write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(job.name,meta["train_rows"],len(cases),round(meta['duration'],3))

if __name__ == '__main__':
    main()
