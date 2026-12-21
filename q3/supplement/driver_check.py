"""Independent file-mode calls to the unchanged student driver. No label is copied to cwd."""
from pathlib import Path
from datetime import datetime
import json, time, shutil, subprocess, hashlib, os, sys
import numpy as np
import pandas as pd

out=Path(sys.argv[1]).resolve()
code=out/"code"
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
read=lambda path:json.loads(path.read_text(encoding="utf8"))
load=lambda path:pd.read_csv(path, float_precision="round_trip", parse_dates=["time"])
frozen=read(out/"frozen.json")
for f,(_,hv) in frozen["source"].items():
    assert hv==sha(code/f)
assert sha(code/"run.py")=="707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d"
folder=out/"driver"
folder.mkdir()
env=os.environ.copy()
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    env[k]="1"
env["MPLCONFIGDIR"]=str(out/"mpl")
meta=[]
for fold in (1,2):
    staged=out/"jobs"/f"long_{fold}"
    assert read(out/"completed.json")["hashes"][staged.name]==sha(staged/"out.csv")
    job=folder/staged.name
    job.mkdir()
    for f in ["smooth.py","solar.py","run.py","profile_trees.py","challenger.py"]:
        shutil.copyfile(code/f,job/("solution.py" if f=="challenger.py" else f))
    shutil.copyfile(staged/"train.csv",job/"train.csv")
    expected=load(staged/"out.csv")
    order=expected.case_id.unique()
    assert len(order)==36
    base=None
    for mode in ("normal","reversed"):
        (job/mode).mkdir()
        reverse={cid:f"unit{35-i:03d}" for i,cid in enumerate(order)} if mode=="reversed" else {k:k for k in order}
        for f in ("history.csv","forecast.csv"):
            data=load(staged/f)
            data.case_id=data.case_id.map(reverse)
            data.sort_values(["case_id","time"]).to_csv(job/mode/f,index=False)
        cmd=[sys.executable,"-E","-s","-B","-X","utf8","run.py",mode,mode+".csv"]
        started=datetime.now().astimezone().isoformat()
        start=time.perf_counter()
        event=subprocess.run(cmd,cwd=job,capture_output=True,encoding="utf8",env=env)
        sec=time.perf_counter()-start
        (job/(mode+".log")).write_text(event.stdout+event.stderr,encoding="utf8")
        if event.returncode:raise RuntimeError(event.stderr[-900:])
        p=load(job/(mode+".csv"))
        assert list(p)==["case_id","time","prediction_mw"]
        p.case_id=p.case_id.map({v:k for k,v in reverse.items()})
        assert list(p.case_id.unique())==list(order[::1 if mode=="normal" else -1])
        joined=expected.merge(p,how="left",on=["case_id","time"],validate="one_to_one")
        v=joined.prediction_mw.to_numpy()
        assert len(p)==len(v)==3456 and np.isfinite(v).all()
        if base is None:base=v
        err=float(np.max(abs(v-expected.E_profile.to_numpy())))
        shift=float(np.max(abs(v-base)))
        assert err<1e-9 and shift<1e-10
        meta.append(dict(fold=fold,mode=mode,points=len(v),cases=len(order),delta_mw=err,
                         reversed_delta_mw=shift,seconds=sec,started=started,command=cmd,
                         sha256=sha(job/(mode+".csv"))))
        print(fold,mode,err,shift,round(sec,2),flush=True)
    assert sha(job/"train.csv")==sha(staged/"train.csv")
    assert sha(job/"solution.py")==sha(code/"challenger.py")
    assert sha(job/"run.py")==sha(code/"run.py")
(folder/"checks.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
