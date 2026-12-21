"""核对报告 4.11–4.15 节的存档。只有 --bootstrap 会重新抽取日期。"""
import argparse
from bisect import bisect_left
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HISTORY = ROOT / "experiments/q3"
RECORD = HISTORY / "study_02"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def scores(stage, panel, scope="all"):
    data = (HISTORY / f"study_{stage:02d}/results.json").read_text(encoding="utf-8")
    return [row for row in json.loads(data)["scores"]
            if row["panel"] == panel and row["scope"] == scope]


def close(label, actual, expected, tol=1e-10):
    if not math.isclose(float(actual), float(expected), abs_tol=tol, rel_tol=0):
        raise ValueError(f"{label} 与存档不符：{actual}，期望 {expected}")


def check_screen(data):
    """直接对照已保存的最大统计量。相等也计入尾部，分子分母各加一。"""
    path = RECORD / "screen.csv"
    if sha256(path.read_bytes()).hexdigest() != data["source_sha256"]["screen.csv"]:
        raise ValueError("方向表与原始文件摘要不一致")
    rows = read_csv(path)
    ref = data["screen"]
    maxima = sorted(data["maxima"])
    if (len(maxima) != 5000 or not all(math.isfinite(v) and v >= 0 for v in maxima)
            or len(rows) != ref["count"] or len({r["feature"] for r in rows}) != 23038):
        raise ValueError("最大统计量或方向表不完整")
    for row in rows:
        value = abs(float(row["score"]))
        if not math.isfinite(value):
            raise ValueError(row["feature"])
        tail = len(maxima) - bisect_left(maxima, value)
        close(row["feature"], (1 + tail) / (1 + len(maxima)), row["maxT_p"], 1e-14)

    best = max(rows, key=lambda r: abs(float(r["score"])))
    rejected = sum(float(row["maxT_p"]) < .05 for row in rows)
    if best["feature"] != ref["first"] or rejected != ref["rejected"]:
        raise ValueError("最大绝对统计量对应的方向或拒绝数不符")
    close("统计量", best["score"], ref["score"])
    close("最小校正 p", best["maxT_p"], ref["min_p"])
    print(f"GLS 残差  {len(rows):,} 项  最小校正 p = {ref['min_p']:.6f}  拒绝 {rejected} 项")
    print(f"最大绝对统计量对应 {best['feature']}  T = {float(best['score']):.4f}")


def check_daily(data):
    if sha256((RECORD / "protocol.md").read_bytes()).hexdigest() != data["protocol_sha256"]:
        raise ValueError("第 2 轮协议与存档不符")
    rows = data["daily"]
    if [row[0] for row in rows] != list(range(91, 366)) or data["quarter_days"] != [91, 92, 92]:
        raise ValueError("三季日期不完整")
    cols = data["daily_columns"][1:]
    means = {name: math.fsum(col) / len(rows)
             for name, col in zip(cols, list(zip(*rows, strict=True))[1:], strict=True)}
    archived = json.loads((RECORD / "results.json").read_text(encoding="utf-8"))
    full = next(r for r in archived["scores"] if r["group"] == "panel" and r["key"] == "rolling")
    for name, value in means.items():
        close(name, value, full[name])
    for pair in data["pairs"]:
        close(pair["model"], means[pair["model"]] - means[pair["against"]], pair["change_pp"])
    mc = next(p for p in data["pairs"] if (p["model"], p["against"]) == ("MC_joint", "GLS"))
    print(f"MC_joint − GLS  {mc['change_pp']:.5f} 个百分点  "
          f"存档 95% 区间 [{mc['ci95_low']:.5f}, {mc['ci95_high']:.5f}]")
    return means


def risk_groups():
    """表 13 只使用联合模型 J 的条件风险，按基础后验的最大分量分组。"""
    rows = read_csv(HISTORY / "study_05/risk.csv")
    cases = {f"{site}{day:03d}" for site in "ABC" for day in range(91, 366)}
    if len(rows) != 825 or {row["case"] for row in rows} != cases:
        raise ValueError("模型 J 的站日不完整")
    bins = {"all": rows, "lt90": [], "90_99": [], "ge99": []}
    for row in rows:
        prob = float(row["probability"])
        if not 0 <= prob <= 1:
            raise ValueError(row["case"])
        close(row["case"], float(row["risk_Median"]) - float(row["state_risk"]), row["state_value"])
        bins["lt90" if prob < .90 else "90_99" if prob < .99 else "ge99"].append(row)
    out = {}
    for scope in ("all", "conf"):
        for rec in scores(5, "main", scope):
            if rec["law"] != "J":
                continue
            group = rec["group"]
            items = bins[group]
            close(group, len(items), rec["n"])
            out[group] = {"n": len(items)}
            for key in ("risk_Median", "state_risk", "state_value", "Median"):
                value = math.fsum(float(t[key]) for t in items) / len(items)
                close(group, value, rec[key])
                out[group][key] = value
    return out


def check_tables(means):
    """按报告的显示精度核对表 12–14，条件风险和实测误差分开处理。"""
    def table(n):
        return read_csv(ROOT / f"report/source/table_{n}.csv")

    def percent(row, column, raw):
        close(column, row[column].removesuffix("%"), round(float(raw), 4), 1e-12)

    fourth = {r["method"]: r["nMAE"] for r in scores(4, "main") if r["group"] == "all"}
    for row in table(12):
        name = row["方法"]
        percent(row, "nMAE ↓", means[name] if name in means else fourth[name])

    risks = risk_groups()
    for row, group in zip(table(13), ("all", "lt90", "ge99"), strict=True):
        record = risks[group]
        close(group, record["n"], row["站日"])
        close(group, float(record["risk_Median"]) - float(record["state_risk"]), record["state_value"])
        for label, field in (("原风险", "risk_Median"), ("已知类别", "state_risk"),
                             ("下降（百分点）", "state_value")):
            percent(row, label, record[field])
    print("模型 J  已知天气类别的模拟风险降幅（百分点）",
          "  ".join(f"{label} {risks[k]['state_value']:.4f}"
                    for k, label in (("all", "总体"), ("lt90", "低于 0.90"), ("ge99", "至少 0.99"))))

    for panel, col in (("quarter", "三站 ↓"), ("quarter_out", "留站 ↓")):
        record = next(r for r in scores(8, panel) if r["group"] == "all")
        for row in table(14):
            percent(row, col, record[row["方法"]])
    print("表 12–14 与第 2、4、5、8 轮记录一致")


def bootstrap(data):
    """第 2 轮配对区间。日损失已按三站等权汇总，同一天所有方法共享抽样索引。"""
    import numpy as np

    values = np.asarray(data["daily"], dtype=float)[:, 1:]
    names = data["daily_columns"][1:]
    rng = np.random.default_rng(data["bootstrap_seed"])
    width = data["block_days"]
    indices, offset = [], 0
    for length in data["quarter_days"]:
        starts = rng.integers(0, length, (10_000, math.ceil(length / width), 1))
        blocks = (starts + np.arange(width)) % length
        indices.append(blocks.reshape(10_000, -1)[:, :length] + offset)
        offset += length
    means = values[np.column_stack(indices)].mean(axis=1)
    for pair in data["pairs"]:
        left, right = pair["model"], pair["against"]
        diff = means[:, names.index(left)] - means[:, names.index(right)]
        bounds = np.quantile(diff, [.025, .975, .025 / 6, 1 - .025 / 6])
        fields = ("ci95_low", "ci95_high", "simult_low", "simult_high")
        for name, value in zip(fields, bounds, strict=True):
            if name in pair:  # MC_regression 是单列的敏感性对照
                close(f"{left} - {right} {name}", value, pair[name])
        print(f"{left} - {right}  95% 区间 [{bounds[0]:.5f}, {bounds[1]:.5f}] 个百分点")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="按原种子复算第 2 轮七日块配对区间")
    args = parser.parse_args()
    data = json.loads((RECORD / "evidence.json").read_text(encoding="utf-8"))
    check_screen(data)
    check_tables(check_daily(data))
    if args.bootstrap:
        bootstrap(data)


if __name__ == "__main__":
    main()
