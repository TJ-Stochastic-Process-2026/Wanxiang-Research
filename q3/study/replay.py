"""Reproduce the research on public data. No change to the frozen decision or any hyperparameter."""
import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"


def offline(event,args):
    if event in ("socket.connect","socket.getaddrinfo","socket.sendto"):
        raise PermissionError("Offline study")


sys.addaudithook(offline)
import pandas as pd
import assess
import baseline
import development
import latent
import profile_weather
import sensitivity
import shift


def read(name):
    return json.loads((CODE/name).read_text(encoding="utf8"))


def save(path,record):
    path.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def history(raw,folder):
    folder.mkdir()
    raw[raw.time.str[:10]<="2025-06-30"].to_csv(folder/"prefix.csv",index=False)
    (folder/"plan.json").write_bytes((CODE/"history.json").read_bytes())
    profile_weather.main(folder)
    latent.main(folder)
    sensitivity.main(folder)


def validate(raw,student,root,period,plan):
    """Keep observations in this controller, save them only after predictions are closed."""
    cutoff,n = plan["periods"][period]
    d = root/period
    inp = d/"input"
    inp.mkdir(parents=True)
    train = raw[raw.time.str[:10]<=cutoff]
    train.to_csv(inp/"train.csv",index=False)
    histories,forecasts,labels,dates = [],[],[],[]
    for site,site_df in raw[raw.time.str[:10]>cutoff].groupby("site"):
        for i in range(n):
            block = site_df.iloc[i*768:(i+1)*768]
            assert len(block)==768
            cid = f"{site}{i+1:02d}"
            h = block.iloc[:672].assign(case_id=cid)
            f = block.iloc[672:,:5].assign(case_id=cid)
            histories.append(h)
            forecasts.append(f)
            labels.append(block.iloc[672:].assign(case_id=cid))
            dates.append(dict(case_id=cid,site=site,fit_end=cutoff,history_start=h.time.iloc[0][:10],
                              history_end=h.time.iloc[-1][:10],target_day=f.time.iloc[0][:10]))
    schedule = pd.DataFrame(dates)
    assert len(schedule)==3*n
    if period=="sealed":
        assert schedule.target_day.unique().tolist()==plan["targets_sealed"]
    schedule.to_csv(d/"calendar.csv",index=False)
    pd.concat(histories).to_csv(inp/"history.csv",index=False)
    pd.concat(forecasts).to_csv(inp/"forecast.csv",index=False)
    inputs = {f:sha(f) for f in inp.iterdir()}
    # The worker only receives three visible input tables and the verified driver code.
    command = [sys.executable,"-I","-B","-X","utf8",CODE/"infer.py",inp,d,period,student]
    subprocess.run(command,cwd=d,check=True)
    assert all(sha(f)==h for f,h in inputs.items())
    truth = pd.concat(labels,ignore_index=True)
    truth[["case_id","time","site","capacity_mw","power_mw","lmd_ghi","lmd_temp"]].to_csv(
        d/"truth.csv",index=False)
    assess.score(d,truth,n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student",required=True,type=Path,help="Original student package directory")
    parser.add_argument("--out",required=True,type=Path,help="New output folder")
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Do not disable checks")
    student,root = args.student.resolve(), args.out.resolve()
    if root.is_relative_to(student) or root.is_relative_to(CODE):
        raise ValueError("Use a new directory outside both input folders")
    raw = pd.read_csv(io.BytesIO(baseline.checked(student,"train.csv")),dtype=str,keep_default_na=False)
    assert list(raw)==["site","time","capacity_mw","nwp_ghi","nwp_temp","lmd_ghi","lmd_temp","power_mw"]
    assert list(raw.site.unique())==["A","B","C"]
    for _,data in raw.groupby("site"):
        assert pd.DatetimeIndex(data.time).equals(pd.date_range("2025-01-01",periods=365*96,freq="15min"))
    root.mkdir(parents=True)
    started = datetime.now().astimezone().isoformat()
    tick = time.monotonic()
    timing = {}
    def step(name,fn,*params):
        start = time.monotonic()
        print(f"Starting {name}",flush=True)
        fn(*params)
        timing[name] = time.monotonic()-start
    driver = baseline.load_driver(student,root)
    step("history",history,raw,root/"history")
    prefix = raw[raw.time.str[:10]<="2025-10-04"]
    x = pd.read_csv(io.StringIO(prefix.to_csv(index=False)),parse_dates=["time"],float_precision="round_trip")
    assert len(x)==79776
    step("development",development.main,x,root/"development",read("development.json"),driver)
    plan = read("validation.json")
    for name in ("sealed","simulation","official"):
        step(name,validate,raw,root/"baseline_code",root,name,plan)
    step("analysis",assess.main,root,plan)
    step("risk",shift.main,root)
    print(pd.read_csv(root/"analysis/cross_period.csv").round(6).to_string(index=False))
    deps = {s.split("==")[0]:version(s.split("==")[0]) for s in
            (CODE/"requirements.txt").read_text(encoding="utf8").splitlines() if s}
    save(root/"manifest.json",dict(started=started,elapsed=time.monotonic()-tick,seconds=timing,
         python=sys.version,packages=deps,student=baseline.HASHES,threads=1,
         source={p.name:sha(p) for p in sorted(CODE.iterdir()) if p.suffix in (".py",".json",".txt")},
         outputs={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*")) if p.is_file()}))


if __name__=="__main__":
    main()
