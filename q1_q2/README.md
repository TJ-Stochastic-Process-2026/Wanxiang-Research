# 第一、二题　station00 滚动评测

第一题参照报告第 2.3 节所列的官方示例 `packages/energy-expert/examples/pvod_models_pipeline.py` 复现 SeasonalNaive 和 AutoRidge。第二题沿用同一流程，加入 Median7 和 AutoRandomForest。两题共用 `q1_q2/replay.py`，按原实验选定的参数重新拟合模型，调用官方流程计算验证排名、滚动测试误差和组合预测。`analysis.py` 汇总分组指标并分析典型高误差时段。

## 环境与运行

使用 [Wanxiang Fork](https://github.com/TJ-Stochastic-Process-2026/Wanxiang) 或[上游项目](https://github.com/SLAI-wanxiang-automl/Wanxiang)的完整副本，提交号 `065315cc5542dcdc6963332a47c5f21e691dbae8`。示例中的 `$repo` 指向 Wanxiang 根目录，数据在仓库内的 `packages/energy-expert/dataset/PVOD/station00.csv`。程序按 LF 换行计算数据和源码的 SHA-256，核对 `fixed.json` 中的校验值后从该仓库导入官方模块。

使用 Windows 11 x64、CPU、CPython 3.11.14，在研究仓库根目录执行以下 PowerShell 命令。`requirements.txt` 取自官方依赖锁，附发行文件哈希。离线安装时在 `pip install` 后加 `--no-index --find-links ..\wheels`，预先备好相应 wheel。Fugue 0.9.5 的撤回提示涉及 Databricks 兼容性，本实验使用本地计算。

```powershell
$repo = (Resolve-Path '..\Wanxiang').Path
py -3.11 -m venv .venv-rolling
$py = '.\.venv-rolling\Scripts\python.exe'
& $py -m pip install --only-binary=:all: --require-hashes -r .\q1_q2\requirements.txt
& $py -m pip check
& $py -I -B -X utf8 .\q1_q2\replay.py --wanxiang $repo --out ..\results_steps\rolling --inner --jobs 4
```

`--out` 指向官方仓库外尚未创建的目录。`--inner` 逐折复算训练集内各组参数的误差，`--jobs` 指定这一步的并行进程数（1 至 8）。省略 `--inner` 时，程序直接进行验证、测试和案例分析。

在装有宋体和 Times New Roman 的环境中，可按下列命令重画图 1、图 2。将输入改为上一步实际的输出目录，绘图结果另存到新目录，含 CSV、SVG、PDF 和 600 DPI PNG。

```powershell
& $py -I -B -X utf8 .\q1_q2\figures.py ..\results_steps\rolling --out ..\results_steps\plot12
```

## 训练集内调参与模型选择

原实验使用 MLForecast 1.0.2 默认的 `TPESampler(seed=0)`。Optuna 4.5.0 的 `n_startup_trials` 默认为 10，岭回归和随机森林各试了 3 组参数，均处于随机采样阶段。参数组合从 0 开始编号。两个模型的 1 号配置都未生成可用特征，损失记为正无穷。每个模型有 2 组有效配置。

训练集共 9,481 个时点。从末端向前划出 91 个完整的验证窗口，首折用 745 个时点训练，随后每折增加 96 个时点并重新拟合。

| 配置编号 | 目标变换与特征 | AutoRidge 截距及岭系数 | 岭回归内层 MAE ↓ | 森林重采样及深度 | 森林内层 MAE ↓ |
|---|---|---|---:|---|---:|
| 0 | 1、96 步差分后标准化，滞后 1 步的指数加权均值，系数 0.9 | 否，6.028030997340368 | 0.223875 | 否，7 | **0.314491** |
| 1 | 1 步差分后标准化，空特征 | 是，8.326365835633831 | 无效 | 是，9 | 无效 |
| 2 | 1、96 步差分后标准化，滞后 96 步 | 否，4.562047171833269 | **0.213670** | 否，6 | 0.447633 |

内层 MAE 最低的是 AutoRidge 的 2 号配置和 AutoRandomForest 的 0 号配置。`replay.py` 从 `fixed.json` 读取这两组参数。指定 `--inner` 时，程序逐折复算有效配置的误差，并标记缺少特征的配置。两题共用岭回归的复算结果。

验证和测试时，`FixedMLForecastWindowAdapter` 直接接收选定配置，`selection.json` 中的 `tuning_logs` 因此为空。官方流程按验证 MAE 排名，并以验证误差的倒数为权重组合预测。

森林使用 64 棵树、平方误差准则、每个叶节点至少 5 个样本，单线程拟合。主种子为 2026，另以 3407、2027 检查种子影响。第一题以 2026 为绘图种子抽取 5 个测试窗口，图 1 使用其中最早一窗。

## 预测与分组

数据间隔为 15 分钟。预测长度、步长和季节周期均为 96 个时点，历史窗口为 672 个时点。第一题沿用官方示例的气象字段设置，第二题只传入序列标识、时间和历史功率。四种方法均根据历史功率预测。验证集和测试集各含 32 个完整窗口，每种方法在每段预测 3,072 个时点。每个窗口开始前更新历史记录，段内模型参数保持固定。

第二题用预测起点前两个完整窗口的实测辐照度计算历史变化指数，取训练集内 91 个起点的指数中位数（约 0.160270）为阈值。指数小于或等于阈值的 18 个测试窗口归入低变化组，其余 14 个归入高变化组。配对区块重采样以 3407 为种子，连续 3 窗为一块，重复 5,000 次，另核对块长 2、5。目标窗口的实测气象用于事后误差诊断。

## 输出索引

以下路径相对于 `--out`。第一题按验证误差排名为 AutoRidge、SeasonalNaive，测试 MAE 分别为 0.350358、0.372719。第二题按验证误差排序的四个单模型依次为 Median7、AutoRidge、SeasonalNaive、AutoRandomForest。

| 位置 | 内容 |
|---|---|
| `q1/official/` | 两法滚动结果、`test_windows.png` 与 `plotted_test_windows.csv` |
| `q2_2026/official/` | 四法主比较。`q2_3407/official/`、`q2_2027/official/` 仅复核森林 |
| 各 `official/` 下的 `selection.json`、`validation_scores.csv`、`test_comparison_scores.csv` | 划分、排名、验证与各方法的测试指标。`test_scores.csv` 只列验证第一名 |
| 各 `official/` 下的 `validation_模型名.csv` 和 `test_comparison_forecasts.csv` | 逐点预测、起点、步长、真值与误差 |
| `q2_2026/analysis/` | `metrics.csv` 分组指标、`windows.csv` 逐窗误差、`case.csv` 典型时段、`paired_blocks.csv` 配对区间、`forest_seeds.csv` 种子对照 |
| `q2_2026/analysis/diagnosis.json` | 场景间误差差值变化、零辐照时点的误差分解及高误差窗口后续表现 |
| `inner.json` | 指定 `--inner` 时生成，按配置列出各折 MAE。无效配置的平均误差为 `null`，原因见 `status` |
| `replay.json`、`q2_2026/analysis/analysis.json` | 版本、输入文件校验值、运行时长、选定的配置编号及分组结果 |
