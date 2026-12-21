"""核对指定目录的复算结果。仅用标准库，数值均读取原精度记录。"""
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(path, expected, skip=(), keys=()):
    rows = table(path)
    if not rows or len(rows) != len(expected):
        raise ValueError(f"{path} 行数不匹配")
    if keys:
        def key(row):
            return tuple(row[k] for k in keys)
        rows.sort(key=key)
        expected=sorted(expected,key=key)
        if len({key(row) for row in rows})!=len(rows):
            raise ValueError(f"{path} 存在重复组合")
    worst = 0.
    for index,(actual,ref) in enumerate(zip(rows,expected),2):
        if (set(ref)-set(skip)) != set(actual):
            raise ValueError(f"{path} 第 {index} 行的字段不匹配")
        for key,value in actual.items():
            target = ref[key]
            if value == target:
                continue
            try:
                delta = abs(float(value)-float(target))
            except ValueError:
                delta = math.inf
            if not delta <= 1e-10:
                raise ValueError(f"{path} 第 {index} 行 {key} 与归档不符  {value} / {target}")
            worst = max(delta,worst)
    print(f"{path.name}   {len(rows)} 行   最大绝对差 {worst:.3g}")


def rolling(folder):
    for group, location in [("q1","q1/official"), ("q2","q2_2026/analysis")]:
        for name,expected in read(BASE/group/"station00.json").items():
            compare(folder/location/(name+".csv"),expected)
    runs=read(folder/"inner.json")
    valid=[s for s in runs if s["folds"]==91 and len(s["per_fold_mae"])==91]
    empty=[s for s in runs if s["folds"]==0 and s["trial"]==1 and s["mean_mae"] is None]
    if len(runs)!=12 or len(valid)!=8 or len(empty)!=4:
        raise ValueError("训练内复算不完整，请启用 --inner")
    config=read(ROOT/"q1_q2/fixed.json")
    if read(folder/"replay.json")["selected_trial"] != config["selected_trial"]:
        raise ValueError("验证时使用的配置与存档不符")


def comparison(folder):
    if not (folder/"scores.csv").is_file():
        raise ValueError("请先运行七法比较并启用 --transfer")
    archive=read(BASE/"q3/study_12/results.json")
    values=archive["scores"]
    ref={}
    for r in values:
        if r["group"] not in ("site","all"):
            continue
        row={k:v for k,v in r.items() if k not in ("group","scope","n")}
        row["site"]=r["scope"]
        ref[row["panel"],row["site"]]=row
    order=[(prefix+p,site) for prefix in ("","out_") for p in ("quarter","month","fixed","cold")
           for site in ("A","B","C","all")]
    compare(folder/"scores.csv",[ref[key] for key in order])
    expected=[{"model":row["model"],"quarter":row["quarter"],"month":row["month"],
               "fixed":row["fixed"],"max_regret":row["worst"]} for row in archive["decision"]]
    compare(folder/"comparison.csv",expected)


def statistics(folder):
    archive=read(BASE/"q3/study_12/results.json")
    for k in ("decision","inference","calendar","calendar_pairs"):
        compare(folder/(k+".csv"),archive[k],("closure",) if k=="decision" else (),
                ("panel","days","model","ref") if k=="inference" else ())
    compare(folder/"omit.csv",archive["omit"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    options=["rolling","study","extra","comparison","statistics"]
    for k in options:
        parser.add_argument("--"+k,type=Path)
    parser.add_argument("--driver", type=Path, help="原版 run.py 默认验证的输出日志")
    paths=parser.parse_args()
    if not any(vars(paths).values()):
        parser.error("请至少指定一组复算结果")
    if paths.rolling:rolling(paths.rolling)
    old=read(BASE/"q3/analogs.json")
    if paths.study:compare(paths.study/"analysis/cross_period.csv",old["cross_period"])
    if paths.extra:compare(paths.extra/"analysis/summary.csv",old["supplement"])
    if paths.comparison:comparison(paths.comparison)
    if paths.statistics:statistics(paths.statistics)
    if paths.driver:
        actual = paths.driver.read_text(encoding="utf-8-sig").strip().splitlines()
        expected = ["SeasonalNaive validation nMAE = 2.4727%", "solution validation nMAE = 1.2144%"]
        if actual != expected:
            raise ValueError(f"默认验证与报告表 18 不符  {actual}")
        print("Half 与 SeasonalNaive 的默认验证结果吻合")
