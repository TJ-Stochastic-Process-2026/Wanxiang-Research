# 光伏功率的滚动评测与次日预测

同济大学《随机过程》期末作业 · [TJ-Stochastic-Process-2026](https://github.com/TJ-Stochastic-Process-2026) · [万象项目 Fork](https://github.com/TJ-Stochastic-Process-2026/Wanxiang) · [小组作业仓库](https://github.com/TJ-Stochastic-Process-2026/Wanxiang-Research)

| 提交材料 | 查看与运行 |
|---|---|
| 实验报告 | [PDF 全文](report/光伏功率的滚动评测与次日预测.pdf)（111 页，含代码附录 A–H） |
| 课堂汇报 | [答辩 PPT](presentation/次日光伏功率预测答辩.pptx)（14 页，7 分钟，含逐页备注） |
| 第一、二题 | [滚动评测与场景比较](q1_q2/) · [运行说明](q1_q2/README.md) |
| 第三题 | [Half 评分程序](q3/submission/) · [公开验证与教师文件模式](q3/submission/README.md) |
| 环境与复现 | [三题复现步骤](#从仓库复现三题) · [统一运行入口](reproduce.py) |
| 实验依据 | [按报告表号查实验](experiments/README.md#按报告查结果) · [主表和图件源文件](report/source/) |

第三题采用 Half 预测次日光伏功率。评分时请将 [q3/submission](q3/submission/README.md) 下的 13 个 Python 文件放在同一目录。[run.py](q3/submission/run.py) 调用 [solution.py](q3/submission/solution.py)，根据同站过去七天的观测和次日气象预报，一次给出全天 96 个功率值。

## 三题结果

| 任务 | 主要结果 | 复现入口 |
|---|---|---|
| 第一题 · 路线 B | AutoRidge 验证排名第一，测试 MAE 为 0.350358，SeasonalNaive 的测试 MAE 为 0.372719 | [滚动评测](q1_q2/README.md) |
| 第二题 · 四种方法比较 | 在 18 个低变化窗口中，AutoRidge 的测试 MAE 最低（0.295353）。在 14 个高变化窗口中，Median7 最低（0.392753） | [分组与误差分析](q1_q2/README.md#预测与分组) |
| 第三题 · 公开验证 | 三站共 12 例，Half 平均 nMAE 为 1.2144%，原版岭回归为 1.8383% | [评分说明](q3/submission/README.md) |
| 第三题 · 滚动比较 | 4–9 月共 549 个站日。按季更新时，Half 的三站平均 nMAE 为 2.5277%，C_smooth 为 3.0722% | [七种方法比较](q3/comparison/README.md) |

[Half](experiments/q3/half.md) 逐时隙取 Support 和 Guard 预测功率的平均值。按季更新时，两者只在 19 个站日给出不同预测。综合按季更新、按月更新和固定训练三种设置，Half 的最大后悔值最小。按月更新时 Support 略优。按季更新并留出一个场站验证时，Combo 的 nMAE 为 2.5249%，低于 Half 的 2.5333%。详见[最终选型记录](experiments/q3/study_12/README.md)。

## 从仓库复现三题

在 Windows x64 上，从仓库根目录打开 PowerShell。安装依赖后即可用 CPU 离线复算。只运行 Half 时，按[评分说明](q3/submission/README.md)准备一个环境即可。分项实验入口见[第三题目录](q3/README.md)。

### 1. 准备输入

- 前两题使用 [Wanxiang 指定版本](https://github.com/TJ-Stochastic-Process-2026/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8) 下的 `packages/energy-expert/dataset/PVOD/station00.csv`。仅在没有官方副本时执行下面两行。
- 将教师发放的学生包解压到仓库同级的 `Wanxiang_PV_Student` 目录。目录下应直接包含原始 `train.csv`、`run.py` 和 `solution.py`。其中的 `solution.py` 用于在相同预测窗口下复算原版岭回归。

```powershell
git clone https://github.com/TJ-Stochastic-Process-2026/Wanxiang.git ..\Wanxiang
git -C ..\Wanxiang switch --detach 065315cc5542dcdc6963332a47c5f21e691dbae8
```

### 2. 安装独立环境

前两题和第三题的早期研究各用一个 CPython 3.11.14 环境，前两题按官方锁定版本安装依赖。第三题的七种方法比较和 Half 评分使用 CPython 3.12.14。离线安装时，先备齐 wheel 文件，再在 `pip install` 后加 `--no-index --find-links ..\wheels`。

```powershell
py -3.11 -m venv .venv-rolling
py -3.11 -m venv .venv-study
py -3.12 -m venv .venv-pv
& .\.venv-rolling\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r .\q1_q2\requirements.txt
& .\.venv-study\Scripts\python.exe -m pip install --only-binary=:all: -r .\q3\study\requirements.txt
& .\.venv-pv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r .\q3\submission\requirements.txt
```

### 3. 运行并核对

```powershell
& .\.venv-pv\Scripts\python.exe -I -B -X utf8 .\reproduce.py --out ..\results_full
```

[统一入口](reproduce.py)按固定配置复算三题，最后调用[结果检查程序](tests/check_results.py)，将核对结果写入 `check.log`。表 12–14 的六种方法比较、条件风险估计和留一站验证沿用历次实验记录，协议和数据见[实验索引](experiments/README.md#按报告查结果)。

[外部方案与本组工作](experiments/q3/sources.md)列出第三题各方法的来源和本组所做的改动。[补充统计检验](q3/comparison/README.md#补充统计检验)可直接核对存档中的残差方向检验和条件风险，也可从站日误差复算配对区间和最终选型。

示例将输出保存在仓库同级目录。统一复算写入 `..\results_full`，分题运行写入 `..\results_steps` 的相应子目录，单独运行 Half 写入 `..\results_driver`。再次运行时请指定新目录，并相应更新后续命令的输入路径。输出含课程数据片段，请保存在本机。

用 `--wanxiang` 和 `--student` 指定万象仓库和学生包的位置。已有环境可通过 `--rolling-python`、`--study-python` 和 `--pv-python` 指定解释器。三组任务默认依次执行，使用 `--parallel` 可同时运行。设置 `--jobs 1` 后，训练集内复算和第三题的滚动比较各使用一个工作进程。

## 统一复算输出

| `results_full/` 下的路径 | 对应内容 | 分步操作 |
|---|---|---|
| `rolling/` | 表 1–3、训练集内各组参数的误差、验证排名、测试误差、典型窗口 | [第一、二题及图 1–2](q1_q2/README.md) |
| `study/` | 表 4–10、天气统计、HMM、三折开发和原版基线，表 18 中的原版回归与 C_smooth | [第三题早期研究](q3/study/README.md) |
| `extra/` | 表 11、六折敏感性、消融与时段验证 | [补充实验及图 4](q3/supplement/README.md) |
| `compare/`、`statistics/` | 表 15–17、分站误差、重采样区间与选择稳定性 | [七种方法比较](q3/comparison/README.md) |
| `driver.log` | 表 18 中昨日同刻与 Half 的公开验证 | [公开验证与文件模式](q3/submission/README.md) |
