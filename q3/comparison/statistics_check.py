"""复核已冻结的第十二轮比较。输入为 replay.py --transfer 生成的 daily.csv。"""
import argparse
from itertools import combinations
import math
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ["C_smooth", "VP", "Combo", "GLS", "Support", "Guard", "Half"]
SCHEDULES = ["quarter", "month", "fixed"]
CUTS = {60: 90, 90: 273, 120: 151, 151: 181, 181: 273, 212: 243, 243: 273}
EPS = 1e-12
DRAWS = 10_000


def panels(daily):
    # 训练截止日不同的预测分开保存。同一预测可以同时属于多个设置。
    columns = ["cut", "day", "site", "held", *METHODS]
    data = pd.read_csv(daily, usecols=columns, float_precision="round_trip", dtype={"held": str})
    data.held = data.held.fillna("")
    keys = ["cut", "day", "site", "held"]
    expected = {(c, d, s, hold) for c, end in CUTS.items() for d in range(c+1, end+1)
                for s in "ABC" for hold in ("", s)}
    if len(data) != len(expected) or set(data[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError("期望完整的 28 组训练前缀。请核对 --transfer、日期、站点和重复行")
    if not data.C_smooth.isna().equals(data.held.ne("")):
        raise ValueError("C_smooth 仅在三站训练时有定义")
    tab = data.sort_values(["day", "site"]).query("day > 90")
    day = tab.day.to_numpy()
    month = np.searchsorted(sorted(CUTS), day, side="left") - 1
    schedules = [np.where(day <= 181, 90, 181), np.array(sorted(CUTS))[month], np.full(len(tab),90)]
    for held in [False, True]:
        cols = METHODS[int(held):]
        grid = np.stack([tab.loc[(tab.cut == cut) & (tab.held.ne("") == held), cols]
                         .to_numpy().reshape(183,3,len(cols)) for cut in schedules])
        if not np.isfinite(grid).all() or grid.min() < 0:
            raise ValueError("日损失必须是有限非负数")
        yield ("out_" if held else ""), cols, grid


def block_counts(width, seed):
    # 季度内循环抽取连续日块，同一天的三站共用索引。
    rng = np.random.default_rng(seed)
    def sample(n):
        start = rng.integers(0,n,(DRAWS, math.ceil(n/width)))
        return ((start[...,None]+np.arange(width)) % n).reshape(DRAWS,-1)[:,:n]
    idx = np.column_stack([sample(91),sample(92)+91])
    counts = np.zeros((DRAWS,183),dtype=np.int16)
    np.add.at(counts,(np.arange(DRAWS)[:,None],idx),1)
    return counts


def schedules_for_calendar(sync):
    # 每季 6 日，间隔至少 8 天。先在压缩日期轴无放回抽取，再检查季度交界。
    rng = np.random.default_rng(20260731 if sync else 20260732)
    needed = DRAWS if sync else DRAWS*3
    offset = 7*np.arange(6)
    dates = []
    while len(dates) < needed:
        q2 = np.sort(rng.choice(56,6,replace=False)) + offset
        q3 = np.sort(rng.choice(57,6,replace=False)) + 91 + offset
        if q3[0] - q2[-1] >= 8:
            dates.append(np.concatenate([q2,q3]))
    return np.array(dates).reshape(DRAWS,1 if sync else 3,12)


def intervals(prefix, cols, grid, counts, records):
    comparisons = len(SCHEDULES)*math.comb(len(cols),2)
    mean = grid.mean(axis=2)
    bounds = np.zeros((3,2,len(cols)))
    for i, panel in enumerate(SCHEDULES):
        for b, (width, weights) in enumerate(counts.items()):
            samples = weights @ mean[i] / 183
            for left, right in combinations(range(len(cols)),2):
                delta = samples[:,right] - samples[:,left]
                low, lo, hi, high = np.quantile(delta,[.025/comparisons,.025,.975,1-.025/comparisons])
                records.append(dict(panel=prefix+panel,days=width,model=cols[right],ref=cols[left],
                                    family=comparisons,delta=mean[i,:,right].mean()-mean[i,:,left].mean(),
                                    lo=lo,hi=hi,bonf_lo=low,bonf_hi=high))
                if left==0:
                    bounds[i,b,right]=high
    return bounds


def calendars(prefix, cols, grid, dates, summary, pairs):
    for label, indices in dates.items():
        for panel, values in zip(SCHEDULES,grid):
            means = values[indices, np.arange(3)[:,None]].mean(axis=(1,2))
            tied = means <= means.min(axis=1,keepdims=True)+EPS
            share = (tied/tied.sum(axis=1,keepdims=True)).mean(axis=0)
            for i, model in enumerate(cols):
                sample = means[:,i]
                summary.append(dict(panel=prefix+panel,mode=label,model=model,avg=sample.mean(),
                                    sd=sample.std(ddof=1),p025=np.quantile(sample,.025),
                                    p975=np.quantile(sample,.975),first=share[i],worst05=np.sort(sample)[-500:].mean()))
            for i,k in combinations(range(len(cols)),2):
                gap = means[:,k]-means[:,i]
                pairs.append(dict(panel=prefix+panel,mode=label,model=cols[k],ref=cols[i],mean=gap.mean(),
                                  win=(gap < -EPS).mean(),tie=(np.abs(gap)<=EPS).mean(),loss=(gap>EPS).mean(),
                                  p025=np.quantile(gap,.025),p975=np.quantile(gap,.975),worst05=np.sort(gap)[-500:].mean()))


def tail(grid):
    values = grid.reshape(3,-1,len(METHODS))
    n = math.ceil(values.shape[1]*.05)
    return np.sort(values,axis=1)[:,-n:].mean(axis=1)


def choose(means, risk, eligible):
    regret = means - means.min(axis=1,keepdims=True)
    worst = regret.max(axis=0)
    valid = list(np.flatnonzero(eligible)) or [0]
    # 依次按最大后悔值、按季平均、按季尾部、依赖文件数及原顺序消解并列。
    for metric in (worst,means[0],risk[0],np.array([2,8,6,6,10,11,12])):
        valid = [i for i in valid if metric[i] <= min(metric[valid])+EPS]
    return valid[0], regret, worst


def decision(grid, bounds):
    sites = grid.mean(axis=1)
    quarters = np.stack([grid[:,:91].mean(axis=(1,2)), grid[:,91:].mean(axis=(1,2))],axis=1)
    risk = tail(grid)
    windows = [(a,a+w) for w in [1,7,14] for a in range(184-w)]
    windows.extend(zip([0,30,61,91,122,153],[30,61,91,122,153,183]))
    loss = grid.mean(axis=2)
    deleted = np.stack([np.delete(loss,np.s_[a:b],axis=1).mean(axis=1) for a,b in windows],axis=1)
    def gap(x):
        return (x-x[...,[0]]).reshape(-1,len(METHODS)).max(axis=0)
    eligible = ((bounds.max(axis=(0,1))<0) & (gap(sites)<0) & (gap(quarters)<0)
                & (gap(risk)<=0) & (gap(deleted)<0))
    means = grid.mean(axis=(1,2))
    winner, regret, maximum = choose(means, risk, eligible)
    report = pd.DataFrame(dict(model=METHODS,qualified=eligible,ci_max=bounds.max(axis=(0,1)),
                               site_max=gap(sites),quarter_max=gap(quarters),tail_max=gap(risk),drop_max=gap(deleted),
                               **dict(zip(SCHEDULES,means)),**{k+"_regret":v for k,v in zip(SCHEDULES,regret)},
                               worst=maximum,chosen=np.arange(len(METHODS))==winner))
    removal=[]
    for i,(a,b) in enumerate(windows):
        omit=tail(np.delete(grid,np.s_[a:b],axis=1))
        best,_,cost=choose(deleted[:,i],omit,eligible)
        removal.append(dict(start=a+91,last=b+90,winner=METHODS[best],**dict(zip(METHODS,cost))))
    return report, pd.DataFrame(removal)


def verify(daily, out):
    series=list(panels(daily))
    out.mkdir(parents=True,exist_ok=False)
    counts = {w:block_counts(w, 20260700+w) for w in [7,14]}
    dates = {"sync":schedules_for_calendar(True),"ind":schedules_for_calendar(False)}
    ci, results, pairs = [], [], []
    for prefix, cols, grid in series:
        bounds=intervals(prefix,cols,grid,counts,ci)
        calendars(prefix,cols,grid,dates,results,pairs)
        if not prefix:
            report, removal=decision(grid,bounds)
    for name, rows in [("inference",ci),("calendar",results),("calendar_pairs",pairs),
                       ("decision",report),("omit",removal)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,mode="x")
    print(report[["model","qualified","quarter","month","fixed","worst","chosen"]].to_string(index=False))
    print(removal.winner.value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args = parser.parse_args()
    verify(args.daily,args.out)
