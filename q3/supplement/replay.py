"""复算公开开发期的补充检验。保留三站至 2025-10-04 的数据，独立于正式提交模型。"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
PLAN_HASH = "b42215e43c2493a132c8923be21c4885dee611758ec0e67468445f8f09bde245"
TRAIN_HASH = "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a"
DIGESTS = {
    "run.py": ["student", "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d"],
    "solution.py": ["student", "b0d1d43c5f93d89425060781daf8e2bebc9d7556c1c18e1bd5977b2adeff6991"],
    "solar.py": ["study", "6f49386a0394f6bea5a44b18681fc5ba48eb2d7352eb4b2f5cb12510b163102b"],
    "smooth.py": ["study", "2368385990326fe3e032ec026f0a6f2726d7eee7ae14c5a573233493468bbf20"],
    "duo.py": ["study", "20bf75712d6500c7b1226be10de1f748a2de96dfd3e3e0b1488db5141fd6899c"],
    "match.py": ["study", "28db0939b59ace9c446f2c259605ba60a10fa17277cb9ec46bb03c92ba0c7078"],
    "path_models.py": ["study", "6aa14bdb19c0174b4fe5360f1c5c35dbdad7d482ceabad5fba2f5c4854c4b750"],
    "analogs.py": ["supplement", "fb440f0b71f7d774bd823f195e1c69810b7ce94268a4a524e1f3cc71a8ff7427"],
    "profile_trees.py": ["supplement", "2409fbb8bdbe26b2894c2dce032714629eb635d2298479e11448709062225db6"],
    "challenger.py": ["supplement", "5e3d2717cad88657d03ba577e82bfaa04ffe907f0d18d1786085ac34fa4f1d27"],
    "worker.py": ["supplement", "4b12a75ca938eb63c5a25d51efea5c4a3056687fb4da8e841d6be3baa5814356"],
    "analysis.py": ["supplement", "d89529bcdcc2b2e5ec9fb53e0c7189f88edb22a4b2c33e67db330280bf452974"],
}
PYTHON = [sys.executable, "-I", "-B", "-X", "utf8"]


def now():
    return dt.datetime.now().astimezone().isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def load(path):
    return pd.read_csv(path, parse_dates=["time"], float_precision="round_trip")


def prepare(student):
    # The original baseline is staged alongside its driver, never imported from the submission.
    sources = {"student": student, "study": STUDY, "supplement": HERE}
    code.mkdir()
    for name, (origin, digest) in DIGESTS.items():
        shutil.copyfile(sources[origin] / name, code / name)
        if sha(code / name) != digest:
            raise ValueError(f"Unexpected source file: {origin}/{name}")
    shutil.copyfile(HERE / "protocol.json", config)
    if sha(config) != PLAN_HASH:
        raise ValueError("Unexpected protocol")
    cfg = read(config)
    assert cfg["last_day"] == "2025-10-04" and cfg["input"] == "development.csv"
    raw = (student / "train.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_HASH:
        raise ValueError("Expected the original course train.csv")
    # Hash the file as bytes. Skip each held-out suffix without decoding it.
    with io.BytesIO(raw) as src, (out / "development.csv").open("xb") as prefix:
        prefix.write(src.readline())
        for site in ("A", "B", "C"):
            for _ in range(277 * 96):
                prefix.write(src.readline())
            if site != "C":
                for _ in range((365 - 277) * 96):
                    src.readline()
    assert sha(out / "development.csv") == cfg["sha256"]
    deps = [line.split("==")[0] for line in (STUDY / "requirements.txt").read_text(
        encoding="utf-8-sig").splitlines() if line.strip()]
    save(out / "frozen.json", dict(source=DIGESTS, plan=PLAN_HASH, train=TRAIN_HASH,
         started=now(), python=sys.version, packages={name: version(name) for name in deps},
         entry=sha(HERE / "replay.py"), threads_per_fit=1, parallel=3))
    return cfg


keys=["panel","fold","site","time","capacity_mw","power_mw"]
def diagnostic_names():
    return ([f"grid_{k}_{round(b*100)}" for k in cfg["grid"]["k"] for b in cfg["grid"]["bandwidth"]
             if (k,b)!=(320,.62)]+[f"sens_{k}_{side}" for k in cfg["sensitivity"] for side in ("lo","hi")]
            +["ab_"+k for k in cfg["ablation"]])

def stage():
    df=load(out / "development.csv")
    assert list(df.columns)==["site","time","capacity_mw","nwp_ghi","nwp_temp","lmd_ghi","lmd_temp","power_mw"]
    assert df.shape==(79776,8) and not df.isna().any().any()
    index=pd.date_range("2025-01-01",periods=277*96,freq="15min")
    assert str(index[-1].date())==cfg["last_day"]
    bysite={k:g.reset_index(drop=True) for k,g in df.groupby("site")}
    assert sorted(bysite)==['A','B','C']
    for site,g in bysite.items():
        assert pd.DatetimeIndex(g.time).equals(index)
    (out/"jobs").mkdir()
    truth,calendar,jobs={},[],[]
    for label, panel in cfg["panels"].items():
        for fold,end in zip(panel["folds"],panel["ends"]):
            start=end-panel.get("train_days",end)
            job=out/"jobs"/(label+"_"+str(fold))
            job.mkdir()
            shutil.copyfile(config,job/"protocol.json")
            train=pd.concat([g.iloc[start*96:end*96] for g in bysite.values()])
            train.to_csv(job/"train.csv",index=False)
            history,forecast,observed=[],[],[]
            for site,g in bysite.items():
                for i,offset in enumerate(panel["offsets"]):
                    pos=96*(end+offset-1)
                    t=g.iloc[pos:pos+96]
                    cid=f"{site}{i+1:02d}"
                    h=g.iloc[pos-672:pos]
                    assert len(h)==672 and len(t)==96 and h.time.min()>train.time.max()
                    assert t.time.max().date().isoformat()<=cfg["last_day"]
                    history.append(h.assign(case_id=cid)[["case_id",*g.columns]])
                    forecast.append(t.iloc[:,:5].assign(case_id=cid)[["case_id",*g.columns[:5]]])
                    observed.append(t.assign(panel=label,fold=fold,case_id=cid)[["case_id",*keys]])
                    calendar.append(dict(panel=label,fold=fold,case_id=cid,site=site,
                        start=str(train.time.min().date()),end=str(train.time.max().date()),
                        train_days=end-start,history_start=str(h.time.min().date()),
                        history_end=str(h.time.max().date()),target=str(t.time.min().date())))
            pd.concat(history).to_csv(job/"history.csv",index=False)
            pd.concat(forecast).to_csv(job/"forecast.csv",index=False)
            truth[job.name]=pd.concat(observed,ignore_index=True)
            jobs.append(job)
    pd.DataFrame(calendar).to_csv(out/"calendar.csv",index=False,mode="x")
    return jobs,truth

def launch(job):
    cmd=[*PYTHON, str(code/"worker.py")]
    for k,(_,hv) in read(out/"frozen.json")["source"].items():
        assert sha(code/k)==hv
    assert sha(job/"protocol.json")==PLAN_HASH
    save(job/"input.json",dict(time=now(),job=job.name,frozen=sha(out/"frozen.json"),
              hashes={p.name:sha(p) for p in job.glob("*.csv")}))
    event=subprocess.run(cmd,cwd=job,encoding="utf8",capture_output=True)
    (job/"stdout.log").write_text(event.stdout+event.stderr,encoding="utf8")
    if event.returncode:
        print(job.name,event.stderr[-1300:],flush=True)
        raise RuntimeError(job.name)
    print(event.stdout.strip(),flush=True)

def align(frame, path):
    cols=["site","time"]
    reference=load(path)
    assert len(reference)==3456 and reference.time.max() < pd.Timestamp("2025-10-05")
    check=frame[frame.fold>=4].merge(reference,on=cols,validate="one_to_one",suffixes=("", "_old"))
    assert len(check)==3456 and np.array_equal(check.fold-3,check.fold_old)
    metrics=["power_mw","capacity_mw","SeasonalNaive","solution","C_smooth","C_match1","D_tree","E_duo"]
    assert np.isfinite(check[[k+"_old" for k in metrics]].to_numpy()).all()
    delta={k:float(abs(check[k]-check[k+"_old"]).max()) for k in metrics}
    save(out/"alignment.json",dict(count=len(check),max_abs=delta,time=now()))
    assert max(delta.values())<1e-9,delta

def collect(job,targets):
    result=load(job/"out.csv")
    common=["case_id","site","time"]
    assert targets[common].equals(result[common])
    names=cfg["core"]+(diagnostic_names() if job.name.startswith("main_") else [])
    assert set(result)==set(common+names)
    return pd.concat([targets[keys],result[names]],axis=1)

def diagnose():
    """Check the preregistered criteria and describe signed errors after prediction."""
    m0, m1 = "C_smooth", "E_profile"
    raw = load(out / "predictions.csv")
    orig = load(out / "development.csv")

    def tab(name):
        return pd.read_csv(out / "analysis" / (name + ".csv"), float_precision="round_trip")

    co = tab("contrasts")
    summary = tab("summary").set_index(["panel", "model"])
    primary=co[(co.panel=="main")&(co.candidate==m1)&(co.reference==m0)&(co.block==2)].iloc[0]
    folds=tab("folds")
    long=folds[(folds.panel=="long")&(folds.model==m1)]
    criteria=dict(mean_gain_ge_003=bool(primary.delta<=-.03),improve_4_of_6=bool(primary.better_folds>=4),
                  station_harm_le_010=bool(max(primary.A,primary.B,primary.C)<=.10),
                  both_long=bool(len(long)==2 and (long.delta<0).all()),
                  dense=bool(summary.loc[("dense",m1),"delta"]<0))
    # Separately derive the decision and the paired primary interval from point errors.
    core=raw[raw.panel=="main"].copy()
    delta=((core.E_profile-core.power_mw).abs()-(core.C_smooth-core.power_mw).abs())*100/core.capacity_mw
    days=delta.groupby(core.time.dt.normalize()).mean().values
    assert np.isclose(days.mean(),primary.delta,atol=1e-11)
    assert int((days.reshape(6,4).mean(1)<0).sum())==primary.better_folds
    assert int((days<0).sum())==primary.wins
    rng=np.random.default_rng(3407)
    idx=rng.integers(0,len(days),(10000,12))
    samples=(days[idx]+days[(idx+1)%len(days)]).mean(1)*.5
    np.testing.assert_allclose(np.quantile(samples,[.025,.975]),[primary.lo,primary.hi],atol=1e-11,rtol=0)
    # Descriptive decomposition. A convex average cancels opposing signed errors only.
    case=[]
    for (day,s),part in core.groupby([core.time.dt.normalize(),core.site]):
        cap=part.capacity_mw.iloc[0]
        err={m:(part[m].values-part.power_mw.values)*100/cap for m in (m0,"T_profile",m1,"solution","T_nohist")}
        x,y=err[m0],err["T_profile"]
        gain=np.where(x*y<0,np.minimum(abs(x),abs(y)),0)
        np.testing.assert_allclose((abs(x)+abs(y))*.5-gain,abs(err[m1]),atol=1e-10,rtol=0)
        hist=orig.loc[(orig.site==s)&(orig.time>=day-pd.Timedelta(days=1))&(orig.time<day)]
        cur=orig.loc[(orig.site==s)&(orig.time>=day)&(orig.time<day+pd.Timedelta(days=1))]
        row=dict(date=str(day.date()),site=s,opposing=int((x*y<0).sum()),cancel=gain.mean(),
                 previous_kwh=hist.lmd_ghi.sum()/4000,issued_kwh=cur.nwp_ghi.sum()/4000,actual_kwh=cur.lmd_ghi.sum()/4000,
                 observed_mwh=part.power_mw.sum()/4)
        for k,u in err.items():
            row[k]=abs(u).mean()
            row[k+"_mwh"]=part[k].sum()/4
        case.append(row)
    dest=out/"audit"
    dest.mkdir()
    cases=pd.DataFrame(case)
    cases.to_csv(dest/"mechanism.csv",index=False)
    save(dest / "checks.json", dict(primary_criteria=criteria, primary_met=all(criteria.values()),
         upper_below_zero=bool(primary.hi < 0), retain="C_smooth", days_won=int(primary.wins),
         folds_won=int(primary.better_folds), cancellation=float(cases.cancel.mean())))


def main():
    global out, config, code, cfg
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", required=True, type=Path, help="Original student directory")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--reference", type=Path, help="Existing three-fold development/outer.csv")
    parser.add_argument("--check-driver", action="store_true", help="Replay E_profile in both orders")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable checks")
    student, out = args.student.resolve(), args.out.resolve()
    protected = [student, HERE.parent, HERE.parent.parent / "q1_q2"]
    if out.exists() or any(out.is_relative_to(path.resolve()) for path in protected):
        parser.error("Use a new output folder outside the input folders")
    if args.reference is not None and not args.reference.is_file():
        parser.error("Reference table missing")
    tic = time.perf_counter()
    out.mkdir(parents=True)
    code, config = out / "code", out / "protocol.json"
    cfg = prepare(student)
    jobs, truth = stage()
    first = [job for job in jobs if job.name in ("main_4", "main_5", "main_6")]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(launch, first))
        if args.reference is not None:
            align(pd.concat([collect(job, truth[job.name]) for job in first]), args.reference)
            print("Historical point check passed", flush=True)
        list(pool.map(launch, [job for job in jobs if job not in first]))
    result = pd.concat([collect(job, truth[job.name]) for job in jobs], ignore_index=True)
    result.to_csv(out / "predictions.csv", index=False, mode="x")
    save(out / "completed.json", dict(finished=now(), seconds=time.perf_counter()-tic,
         jobs=len(jobs), records=len(result), frozen=sha(out / "frozen.json"),
         predictions=sha(out / "predictions.csv"), calendar=sha(out / "calendar.csv"),
         hashes={job.name: sha(job / "out.csv") for job in jobs}))
    subprocess.run([*PYTHON, str(code / "analysis.py"), str(out)], cwd=out, check=True)
    diagnose()
    if args.check_driver:
        subprocess.run([*PYTHON, str(HERE / "driver_check.py"), str(out)], cwd=out, check=True)
    print("Completed", len(jobs), "jobs in", round(time.perf_counter()-tic, 2), "seconds")


if __name__ == "__main__":
    main()
