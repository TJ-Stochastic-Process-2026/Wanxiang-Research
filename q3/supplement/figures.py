"""从已完成的补充实验统计表生成三组插图及绘图源表，不拟合或选择模型。"""

import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", str((Path(sys.argv[1]) / "mpl").resolve()))

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import findfont
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


WIDTH_CM = 15.9
DPI = 600
INK, NAVY, ORANGE, TEAL = "#212B34", "#174E7A", "#B55316", "#11736C"
GUIDE = "#D8DFE3"
BASE = "C_smooth"
KNOBS = {
    "floor": "带宽下限", "peak": "包络峰值", "span_power": "日长指数",
    "sine_power": "正弦指数", "mask": "入库下限", "denom": "坐标分母下限",
    "trust": "弱光过渡点", "eps": "损失平滑系数", "ridge": "岭惩罚系数",
    "iterations": "迭代轮数", "scale0": "整日水平尺度", "scale1": "曲线起伏尺度",
    "scale2": "偏离程度尺度", "scale3": "当前水平尺度", "scale4": "局部偏离尺度",
    "scale5": "包络高度尺度",
}
ABLATIONS = {
    "raw": "取消辐照校准", "station_only": "仅用本站近邻库",
    "drop_global": "移除前三个整日坐标", "drop_level": "移除整日水平",
    "drop_rough": "移除曲线起伏", "drop_depth": "移除偏离程度",
    "drop_point": "移除当前水平", "drop_local": "移除局部偏离",
    "drop_height": "移除包络高度", "uniform": "改用等权中位数",
    "mean": "改用加权均值", "no_shrink": "取消弱光收缩",
    "no_temp": "移除温度交互项", "no_quadratic": "移除辐照二次项",
    "least_squares": "改用岭最小二乘", "pooled_response": "三站共用功率响应",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canvas(height_cm):
    fig = Figure(figsize=(WIDTH_CM / 2.54, height_cm / 2.54))
    FigureCanvasAgg(fig)
    return fig


def signed(value):
    if abs(value) < .00005:
        return "0.0000"
    return f"{value:+.4f}".replace("-", "−")


def scale(ax, values, axis="y", include_negative=True):
    """显示全量数值并保留零线，不在正负向使用不同刻度。"""
    lo, hi = min(0., np.min(values)), max(0., np.max(values))
    pad = .11 * (hi - lo) if hi > lo else .01
    target = ax.yaxis if axis == "y" else ax.xaxis
    limits = ax.set_ylim if axis == "y" else ax.set_xlim
    limits(lo - pad if include_negative else 0, hi + pad)
    target.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GUIDE, lw=.48)
    if include_negative:
        baseline = ax.axhline if axis == "y" else ax.axvline
        baseline(0, color=INK, lw=.75, zorder=1.4)


def generalization(daily):
    """将长周期内的同一批日期映射到主评测的 6 组，每组 4 日。"""
    methods = ["solution", BASE, "T_profile", "E_profile"]
    regimes = ["main", "long", "fixed85"]
    rows = daily.loc[daily.panel.isin(regimes) & daily.model.isin(methods)].copy()
    rows["date"] = pd.to_datetime(rows.date)
    primary = rows.loc[(rows.panel == "main") & (rows.model == BASE)].set_index("date").fold
    for _, part in rows.groupby(["panel", "model"]):
        if sorted(part.date) != sorted(primary.index):
            raise ValueError("同日比较的日期不同")
    rows["main_fold"] = rows.date.map(primary)
    table = rows.pivot(index=["main_fold", "date"], columns=["panel", "model"], values="macro")
    assert table.shape == (24, 12) and np.isfinite(table.values).all()
    grouped = table.groupby(level=0).mean()
    assert np.array_equal(table.groupby(level=0).size(), [4] * 6)
    date_labels = []
    for _, part in table.groupby(level=0):
        day = part.index.get_level_values("date")
        date_labels.append(f"{day.min():%m/%d}–{day.max():%m/%d}")

    fig = canvas(12.4)
    fig.text(.018, .957, "(a) 每 32 天扩展训练，按四个目标日汇总三站误差", fontsize=10)
    a = fig.add_axes([.135, .588, .84, .265])
    pos = np.arange(6)
    styles = [
        ("原版回归", ORANGE, "///"), (BASE, "#78848C", ""),
        ("T_profile", TEAL, "xxx"), ("E_profile", NAVY, ""),
    ]
    for i, (method, (label, color, hatch)) in enumerate(zip(methods, styles)):
        a.bar(pos + (i - 1.5) * .19, grouped["main", method], width=.169,
              facecolor="white" if hatch else color, edgecolor=color, linewidth=.65,
              hatch=hatch, label=label)
    scale(a, grouped["main"].values, include_negative=False)
    a.set_ylabel("三站平均 nMAE (%)")
    a.set_xticks(pos, [f"第 {i} 折" for i in grouped.index])
    a.set_xlim(-.5, 5.5)
    a.legend(loc="center", bbox_to_anchor=(.46, 1.19), ncols=4, handlelength=1.6)

    fig.text(.018, .486, "(b) 相同日期下的 nMAE 差值（E_profile 减 C_smooth）", fontsize=10)
    b = fig.add_axes([.135, .126, .84, .26])
    settings = [("每 32 天扩展训练", NAVY, "o"), ("每 96 天扩展训练", ORANGE, "^"),
                ("每 32 天取最近 85 天", TEAL, "s")]
    changes = []
    for i, (panel, (label, color, marker)) in enumerate(zip(regimes, settings)):
        diff = grouped[panel, "E_profile"] - grouped[panel, BASE]
        changes.append(diff.to_numpy())
        x = pos + .18 * (i - 1)
        b.vlines(x, 0, diff, color=color, linewidth=1.05)
        b.plot(x, diff, marker=marker, ls="none", mew=1, ms=4.3, color=color,
               mfc="white" if i else color, label=label)
    scale(b, changes)
    b.set_xticks(pos, date_labels)
    b.set_xlim(-.5, 5.5)
    b.set_ylabel("差值（百分点）")
    b.set_xlabel("2025 年各组首末目标日（月/日）", labelpad=5)
    b.legend(loc="center", bbox_to_anchor=(.46, 1.19), ncols=3, handlelength=1)
    return fig, {"generalization": rows.sort_values(["date", "panel", "model"])}


def forest(fig, rect, count, breaks):
    """等距排版，分组行之间留白。返回坐标轴、数据行位置和版面行位置。"""
    y = np.arange(count, dtype=float)
    for cut in breaks:
        y[cut:] += .54
    ax = fig.add_axes(rect)
    ax.set_ylim(y[-1] + .5, -.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for cut in breaks:
        ax.axhline((y[cut - 1] + y[cut]) / 2, lw=.55, color=GUIDE, zorder=0)
    return ax, y, rect[1] + rect[3] * (1 - (y + .5) / (y[-1] + 1))


def cell(fig, x, y, value, align="right", color=INK, size=8.7):
    fig.text(x, y, value, fontsize=size, color=color, ha=align, va="center")


def sensitivity(summary, protocol):
    """所有扰动均相对于同一冻结点。数值表另存未舍入值与取值单位。"""
    data = summary.loc[summary.panel == "main"].set_index("model")
    grid, rows = [], []
    default = protocol["default_values"]
    for k in protocol["grid"]["k"]:
        for bw in protocol["grid"]["bandwidth"]:
            anchor = k == default["k"] and bw == default["bandwidth"]
            name = BASE if anchor else f"grid_{k}_{round(100*bw)}"
            grid.append(dict(model=name, k=k, bandwidth=bw, macro=data.at[name, "macro"],
                             delta=data.at[name, "macro"] - data.at[BASE, "macro"]))
    assert set(KNOBS) == set(protocol["sensitivity"])
    for key, label in KNOBS.items():
        low, high = protocol["sensitivity"][key]
        lo_name, hi_name = f"sens_{key}_lo", f"sens_{key}_hi"
        unit = " 倍" if key.startswith("scale") else (
            " W/m²" if key in ("peak", "mask", "denom", "trust") else "")
        rows.append(dict(parameter=key, label=label, low=low, high=high, unit=unit.strip(),
                         settings=f"{low:g} / {high:g}{unit}",
                         model_lo=lo_name, model_hi=hi_name,
                         delta_lo=data.at[lo_name, "delta"], delta_hi=data.at[hi_name, "delta"]))
    grid, rows = pd.DataFrame(grid), pd.DataFrame(rows)
    fig = canvas(15.4)
    fig.text(.018, .966, "(a) 近邻数与核带宽系数的交互（nMAE 相对 C_smooth 的变化）", fontsize=9.8)
    a = fig.add_axes([.151, .714, .596, .211])
    for (bw, part), (color, marker, style) in zip(
        grid.groupby("bandwidth", sort=True),
        [(ORANGE, "^", "--"), (NAVY, "o", "-"), (TEAL, "s", "-.")],
    ):
        a.plot(np.arange(3), part.delta, label=f"{bw:.2f}", color=color, marker=marker,
               ls=style, lw=1.05, mfc="white", mew=1.1, ms=4.5)
    scale(a, grid.delta)
    a.set_ylabel("差值（百分点）")
    a.set_xticks(np.arange(3), grid.k.unique())
    a.set_xlim(-.15, 2.15)
    a.set_xlabel("近邻数（等比间隔）", labelpad=3)
    a.legend(title="带宽系数", loc="center left", bbox_to_anchor=(1.04, .5), handlelength=2.2)

    fig.text(.018, .603, "(b) 单项扰动相对 C_smooth 的变化（负值表示误差降低）", fontsize=9.8)
    b, y, ty = forest(fig, [.342, .092, .43, .436], len(rows), [7, 10])
    cell(fig, .018, .559, "参数", "left")
    cell(fig, .320, .559, "下调 / 上调取值")
    cell(fig, .557, .559, "三站平均 nMAE 差值", "center")
    for i, name in enumerate(("lo", "hi")):
        color, marker = [(NAVY, "o"), (ORANGE, "^")][i]
        x = [.868, .977][i]
        cell(fig, x, .559, ["下调", "上调"][i], color=color)
        fig.add_artist(mpl.lines.Line2D([x - .052], [.559], transform=fig.transFigure,
                       marker=marker, ms=3.7, color=color, mfc=color if i == 0 else "white"))
        values = rows[f"delta_{name}"]
        b.plot(values, y + (i - .5) * .38, ls="none", color=color, marker=marker,
               ms=3.7, mfc=color if i == 0 else "white", mew=.95)
        for pos, number in zip(ty, values):
            cell(fig, x, pos, signed(number))
    for pos, row in zip(ty, rows.itertuples()):
        cell(fig, .018, pos, row.label, "left")
        cell(fig, .320, pos, row.settings, size=8.4)
    scale(b, rows[["delta_lo", "delta_hi"]].values, axis="x")
    b.set_xlabel("差值（百分点）", labelpad=3)
    return fig, {"grid": grid, "sensitivity": rows}


def ablation(contrasts, protocol):
    block = protocol["stats"]["primary_block"]
    subset = contrasts.loc[(contrasts.panel == "main") & (contrasts.reference == BASE)
                           & (contrasts.block == block)]
    assert set(protocol["ablation"]) == set(ABLATIONS)
    rows = subset.set_index("candidate").loc[["ab_" + k for k in ABLATIONS]].reset_index()
    rows["label"] = list(ABLATIONS.values())
    fig = canvas(11.35)
    fig.text(.018, .952, "消融方法减 C_smooth，正值表示改动后误差增大", fontsize=10)
    cell(fig, .018, .896, "消融设置", "left")
    cell(fig, .45, .896, "三站平均 nMAE 差值", "center")
    cell(fig, .766, .896, "均值")
    cell(fig, .976, .896, "95% 分位区间")
    ax, y, ty = forest(fig, [.231, .165, .44, .698], len(rows), [2, 9, 12])
    scale(ax, rows[["delta", "lo", "hi"]].values, axis="x")
    ax.hlines(y, rows.lo, rows.hi, color=NAVY, lw=1)
    for end in (rows.lo, rows.hi):
        ax.vlines(end, y - .16, y + .16, color=NAVY, lw=.75)
    ax.plot(rows.delta, y, ls="none", marker="o", ms=4.1, color=NAVY)
    for pos, row in zip(ty, rows.itertuples()):
        cell(fig, .018, pos, row.label, "left")
        cell(fig, .766, pos, signed(row.delta))
        cell(fig, .976, pos, f"[{signed(row.lo)}, {signed(row.hi)}]")
    ax.set_xlabel("差值（百分点）", labelpad=3)
    cell(fig, .5, .026, f"同日三站配对，循环块长为 {block} 个目标日，"
         f"重复 {protocol['stats']['n']:,} 次。区间未校正多重比较。", "center", size=8.5)
    return fig, {"ablation": rows}


def main(run):
    files = ["analysis/daily.csv", "analysis/summary.csv", "analysis/contrasts.csv", "protocol.json"]
    inputs = {name: sha(run / name) for name in files}
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8-sig"))
    daily, summary, contrasts = [pd.read_csv(run / f, encoding="utf-8-sig",
                                             float_precision="round_trip") for f in files[:3]]
    families = ["Times New Roman", "SimSun"]
    fonts = {name: Path(findfont(name, fallback_to_default=False)).name for name in families}
    mpl.rcParams.update({
        "font.family": families, "font.size": 9.2, "text.color": INK,
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "pv-q3-supplement",
        "axes.edgecolor": "#606A71", "axes.labelcolor": INK, "axes.linewidth": .6,
        "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": .62,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "legend.frameon": False,
        "legend.fontsize": 9, "legend.handletextpad": .5, "legend.columnspacing": 1.5,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    figures = {"generalization": generalization(daily),
               "sensitivity": sensitivity(summary, protocol),
               "ablation": ablation(contrasts, protocol)}
    dest = run / "figures"
    dest.mkdir()
    for name, (fig, sources) in figures.items():
        for key, data in sources.items():
            data.to_csv(dest / f"{key}_frame.csv", index=False, encoding="utf-8")
        fig.savefig(dest / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(dest / f"{name}.svg", metadata={"Date": None})
        fig.savefig(dest / f"{name}.png", dpi=DPI)
    assert inputs == {f: sha(run / f) for f in inputs}
    meta = dict(inputs=inputs, script_sha256=sha(Path(__file__)), fonts=fonts, width_cm=WIDTH_CM,
                dpi=DPI, python=sys.version.split()[0], matplotlib=mpl.__version__,
                numpy=np.__version__, pandas=pd.__version__,
                files={p.name: sha(p) for p in sorted(dest.iterdir())})
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("已导出", list(figures))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
