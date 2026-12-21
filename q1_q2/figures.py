"""重绘报告图 1 与图 2，仅从本轮数值结果取数。使用已安装宋体与 Times New Roman 的环境。"""
import argparse
import os
from pathlib import Path
from xml.etree import ElementTree as ET

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Input from replay.py")
    parser.add_argument("--out", type=Path, required=True, help="New figure directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(args.out / "mpl")
    return args.result, args.out


result, HERE = main()
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from PIL import Image

SIZE_CM = (15.6, 6.8)
INK, BLUE, ORANGE, TEAL, PURPLE = "#24272a", "#144e84", "#b65411", "#00776b", "#77518a"
FONTS = ["Times New Roman", "SimSun"]
mpl.rcParams.update({
    "font.family": FONTS, "font.size": 9.5, "axes.labelsize": 10,
    "axes.labelpad": 4, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK, "axes.linewidth": .65,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 3, "ytick.major.pad": 3,
    "axes.unicode_minus": True, "legend.frameon": False, "legend.fontsize": 9.5,
    "svg.fonttype": "path", "svg.hashsalt": "station00", "pdf.fonttype": 42,
    "path.simplify": False,
})


def canvas():
    f = Figure(figsize=np.array(SIZE_CM) / 2.54, dpi=160)
    FigureCanvasAgg(f)
    return f


def panel(fig, box):
    ax = fig.add_axes(box)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d5d9dc", linewidth=.5)
    return ax


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for element in fig.findobj(mpl.text.Text):
        if element.get_visible() and element.get_text():
            box = element.get_window_extent(renderer)
            assert box.x0 >= 0 and box.x1 <= fig.bbox.width, element
            assert box.y0 >= 0 and box.y1 <= fig.bbox.height, element
    fig.savefig(HERE / (name + ".svg"), metadata={"Date": None})
    fig.savefig(HERE / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(HERE / (name + ".png"), dpi=600)
    svg = ET.parse(HERE / (name + ".svg"))
    assert not svg.findall(".//{*}image") and not svg.findall(".//{*}text")
    paths = [e.get("id", "") for e in svg.findall(".//{*}path")]
    assert all(any(f in p for p in paths) for f in ["SimSun", "TimesNewRoman"])
    with Image.open(HERE / (name + ".png")) as image:
        assert np.allclose(image.info["dpi"], 600, atol=.01)
        assert np.allclose(image.size, np.array(SIZE_CM) * 600 / 2.54, atol=1)
        print(name, image.size, "PNG, PDF, SVG", flush=True)


def time_index(frame, start):
    idx = pd.DatetimeIndex(frame.ds)
    assert idx.equals(pd.date_range(start, periods=96, freq="15min"))
    np.testing.assert_array_equal(frame.lead, np.arange(1, 97))
    return idx


def first(df):
    labels = time_index(df, "2019-05-11 17:45")
    fig = canvas()
    ax = panel(fig, [.092, .224, .889, .608])
    x = np.arange(96)
    ax.plot(x, df.observed, color=INK, lw=1.35, label="实测功率", zorder=4)
    ax.plot(x, df.SeasonalNaive, color=ORANGE, lw=1.15, ls=(0, (4, 2)),
            marker="^", mfc="white", ms=3.3, mew=.85, markevery=(1, 6),
            label="SeasonalNaive", zorder=5)
    ax.plot(x, df.AutoRidge, color=BLUE, lw=1.13, ls=(0, (4, 1.4, 1, 1.4)),
            marker="o", mfc="white", ms=3.4, mew=.9, markevery=(4, 6),
            label="AutoRidge", zorder=6)
    ticks = np.arange(1, 96, 12)
    ax.set_xticks(ticks, labels[ticks].strftime("%H:%M"))
    ax.set_xlim(-.7, 95.6)
    ax.set_ylim(-.16, 4.55)
    ax.set_yticks(np.arange(5))
    ax.set_ylabel("功率（原值）")
    ax.set_xlabel("预测时段    2019-05-11 17:45 至 05-12 17:30")
    fig.legend(loc="upper center", ncols=3, bbox_to_anchor=(.526, 1.005),
               handlelength=3, handletextpad=.6, columnspacing=2.8)
    save(fig, "q1")


def second(df):
    labels = time_index(df, "2019-06-03 17:45")
    np.testing.assert_array_equal(np.flatnonzero(df.selected_2h), np.arange(34, 42))
    d = df.loc[df.selected_2h]
    fig = canvas()
    ax = panel(fig, [.073, .223, .455, .59])
    weather = panel(fig, [.637, .223, .344, .59])
    x = np.arange(len(d))
    ax.plot(x, d.y, color=INK, lw=1.42, marker="o", ms=3.8, label="实测功率")
    for col, color, ls, marker, offset in [
            ("SeasonalNaive", ORANGE, (0, (5, 2)), "^", 0),
            ("AutoRidge", BLUE, "-", "o", 0),
            ("Median7", TEAL, (0, (2, 1)), "s", 1),
            ("AutoRandomForest", PURPLE, (0, (5, 1, 1, 1)), "x", 1)]:
        ax.plot(x, d[col], color=color, label=col, ls=ls, lw=1.02, marker=marker,
                ms=3.8, mfc="white", mew=.95, markevery=(offset, 2))
    ax.set_ylim(0, 4.43)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel("功率（原值）")
    weather.plot(x, d.irradiance, color=INK, marker="o", ms=3.6, lw=1.4,
                 label="当日实测")
    weather.plot(x, d.previous_irradiance, color=ORANGE, marker="^", ms=4,
                 mfc="white", lw=1.2, ls="--", label="前日同刻")
    weather.set_ylim(0, 1030)
    weather.set_yticks(np.arange(0, 1001, 250))
    weather.set_ylabel("辐照度（原值）")
    weather.legend(loc="center left", bbox_to_anchor=(.0, .615),
                   borderaxespad=.2, handlelength=2, handletextpad=.5, fontsize=8.7)
    for axes, ticks in [(ax, [0, 2, 4, 7]), (weather, [0, 2, 4, 7])]:
        axes.set_xlim(-.38, 7.42)
        axes.set_xticks(ticks, labels[d.index[ticks]].strftime("%H:%M"), fontsize=8.75)
    fig.text(.532, .03, "2019-06-04    02:15 至 04:00", ha="center", va="bottom", size=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncols=5,
               bbox_to_anchor=(.5, .998), borderaxespad=.5, fontsize=9.1,
               handlelength=2.2, handletextpad=.45, columnspacing=1.23)
    save(fig, "q2")



root = result / "q1/official"
origin = pd.read_csv(root / "plotted_test_windows.csv").origin.min()
f = pd.read_csv(root / "test_comparison_forecasts.csv", float_precision="round_trip")
f = f.loc[(f.origin == origin) & f.model.isin(["SeasonalNaive","AutoRidge"])]
q1 = f.pivot(index=["ds","lead","y"], columns="model", values="y_pred").reset_index()
q1 = q1.rename(columns={"y":"observed"})[["ds","lead","observed","SeasonalNaive","AutoRidge"]]
q2 = pd.read_csv(result / "q2_2026/analysis/case.csv", float_precision="round_trip")
q1.to_csv(HERE / "q1.csv", index=False)
q2.to_csv(HERE / "q2.csv", index=False)
first(q1)
second(q2)
