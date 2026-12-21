# 第三题　六折验证与补充研究

报告第 4.8 节用 2025 年 1 月 1 日至 10 月 4 日的数据进行六折验证。近邻方法沿用 [study](../study/README.md) 中的实现。Half 的评分入口见 [submission](../submission/README.md)。

## 运行方法

在仓库根目录打开 PowerShell，沿用[三折验证](../study/README.md)的 CPython 3.11.14 环境。已有该环境时，直接设置 `$student` 和 `$study`，从 `pip check` 继续。离线安装时，先备齐 wheel 文件，再在 `pip install` 后加 `--no-index --find-links ..\wheels`。

```powershell
$student = (Resolve-Path '..\Wanxiang_PV_Student').Path
py -3.11 -m venv .venv-study
$study = '.\.venv-study\Scripts\python.exe'
& $study -m pip install --only-binary=:all: -r .\q3\study\requirements.txt
& $study -m pip check
& $study -I -B -X utf8 .\q3\supplement\replay.py --student $student --out ..\results_steps\extra --check-driver
```

`--student` 指向含原始 `train.csv`、`run.py` 和 `solution.py` 的学生包目录。程序核对三份文件的 SHA-256，提取每站前 277 天的数据，再校验这段数据的 SHA-256 和时间索引。每折用训练数据拟合模型，用七天历史和次日预报预测，再按实测功率评分。最多并行三个任务，每个任务采用单线程数值计算。

`--out` 指向学生包和源码目录外尚未创建的目录。保留 `-I -B`，省略会关闭断言检查的 `-O`。输出包含训练数据片段和逐点预测。

示例已启用 `--check-driver`。若已有三折验证结果，可在命令末尾加上 `--reference` 及文件路径。

- `--reference ..\results_steps\study\development\outer.csv` 按场站和时间将第 4–6 折与原三折对齐，核对 3,456 个时点的折号、容量、实测功率及六种预测。结果写入 `alignment.json`。`study` 路径取决于 `q3/study/replay.py` 的 `--out` 设置。
- `--check-driver` 在独立目录中把 `challenger.py` 作为 E_profile 的 `solution.py`，用原版 `run.py` 核对两轮预测。每轮固定模型 96 天，对 36 例分别按原顺序和重新编号后的逆序预测。结果写入 `driver/checks.json`。

## 结果索引

所有路径相对于 `--out`。`protocol.json` 记录训练范围、实验配置、随机种子与比较条件。逐点结果在 `predictions.csv`，其中 `solution` 为原版岭回归。

| 报告位置 | 研究内容 | 主要输出 |
|---|---|---|
| 4.8 | 训练截止与目标日 | `calendar.csv` |
| 4.8 | 近邻数与带宽的 3×3 网格、16 项参数的双侧扰动 | `analysis/summary.csv` 中的 `C_smooth`、`grid_` 与 `sens_` 系列 |
| 4.8，图 4 | 16 项消融及配对区间 | `analysis/contrasts.csv` 中以 `ab_` 开头的候选 |
| 4.8，表 11 | 六折候选与同日比较 | `analysis/summary.csv`、`analysis/folds.csv`、`analysis/contrasts.csv` |
| 附加诊断 | 训练长度、更新频率及目标时段 | `analysis/summary.csv`、`analysis/daily.csv`、`analysis/cross_daily.csv`、`analysis/cross_summary.csv` |
| 附加诊断 | 典型站日、误差抵消与预设条件 | `analysis/extremes.csv`、`audit/mechanism.csv`、`audit/checks.json` |
| 4.8 | E_duo、C_linear 与 C_smooth 的比较 | `analysis/summary.csv`、`analysis/folds.csv`、`analysis/contrasts.csv`，E_duo 与 C_smooth 的封存结果见报告表 10 |

五种设置共 22 个任务。主分析 `main` 分为 6 折，覆盖 24 个目标日。每折保留 15 列基本预测、8 列其他网格点的预测、32 列参数扰动结果和 16 列消融结果。默认网格点采用 C_smooth。

其余四组各保留 15 列基本预测。`fixed85` 和 `long` 与主分析使用相同的目标日，前者只用最近 85 天训练，后者每 96 天更新一次模型。`dense` 另选 126 个目标日，日期与主分析错开，七天历史有重叠。`cold` 用年初的 8 个目标日考察训练期较短时的表现。

## 核对六折结果

三站按目标日同步配对，连续两个目标日为一块，种子 3407，循环抽块 10,000 次。下表可在 `analysis/contrasts.csv` 中按 `panel=main`、`block=2`、`candidate` 和 `reference` 查找。差值按候选减去对照计算，负值表示误差下降。

| 候选 | 对照 | 平均差（百分点） | 95% 配对区间（百分点） | 改善天数 | 改善折数 |
|---|---|---:|---:|---:|---:|
| C_smooth | solution | −0.7509 | [−1.0572, −0.4194] | 20/24 | 6/6 |
| T_profile | T_nohist | −0.1709 | [−0.5136, 0.2040] | 15/24 | 3/6 |
| E_profile | C_smooth | −0.0770 | [−0.2621, 0.1308] | 16/24 | 3/6 |
| E_duo | C_smooth | −0.0852 | [−0.2565, 0.1010] | 15/24 | 5/6 |
| C_linear | C_smooth | −0.0988 | [−0.2782, 0.0603] | 13/24 | 3/6 |

改善天数和折数分别对应 `wins` 和 `better_folds`。`protocol.json` 中“至少四折改善”的标准用于比较 E_profile 与 C_smooth。六折验证中，E_duo 有五折优于 C_smooth。在此前的七个封存日中，E_duo 的平均 nMAE 为 2.1337%，高于 C_smooth 的 2.0058%。C_linear 在六折补充实验中加入。

## 图 4 及其他诊断图

绘图另需 Matplotlib 3.10.6、宋体和 Times New Roman。下列命令读取 `extra/` 中的统计表，在新建的 `extra/figures/` 写入绘图源表、SVG、PDF 和 600 DPI PNG。

```powershell
& $study -m pip install --only-binary=:all: -r .\q3\supplement\requirements.txt
& $study -I -B -X utf8 .\q3\supplement\figures.py ..\results_steps\extra
```
