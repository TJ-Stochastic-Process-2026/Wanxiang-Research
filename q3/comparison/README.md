# 七种预测方法在三个场站的滚动比较

按 [Half 评分说明](../submission/README.md)准备 Python 3.12 环境和原始训练表。在仓库根目录打开 PowerShell。比较程序从 [submission](../submission/) 导入 Half，从 [study](../study/) 导入 `smooth.py` 和 `solar.py` 复算 C_smooth。

```powershell
$pv = (Resolve-Path '.\.venv-pv\Scripts\python.exe').Path
& $pv -I -B -X utf8 .\q3\comparison\replay.py --train ..\Wanxiang_PV_Student\train.csv --out ..\results_steps\compare --transfer --jobs 4
```

`--out` 指向新目录，`--jobs` 指定并行进程数（1 至 8）。三站训练时，程序在每个训练截止日分别拟合七种方法。Half 直接调用 [q3/submission/solution.py](../submission/solution.py)。若不同更新频率对应相同的训练截止日和目标日，程序复用该次预测。

加上 `--transfer` 可同时做留一站验证。对每个训练截止日和留出站，程序用另外两站的数据拟合一次，再用留出站的七天历史和次日预报计算六种方法的预测。C_smooth 依赖目标站的功率响应曲线，只参加三站训练的比较。

| 输出 | 内容 |
|---|---|
| predictions.csv | 每个训练截止日、站点与时隙的功率预测，单位 MW |
| daily.csv | 各站日的 nMAE（%），按装机容量归一化后对全天 96 个时点的绝对误差取平均 |
| scores.csv | 各设置下的分站误差，`all` 为三站等权平均，`out_` 前缀表示留一站验证 |
| comparison.csv | 表 15 的三种更新方式和最大后悔值，差值用百分点 |

主比较覆盖 2025 年第 91–273 天（4–9 月），三种设置各有 183 天、549 个站日。按季更新在第 90、181 天末训练，按月更新在第 90、120、151、181、212、243 天末训练，固定训练只在第 90 天末拟合一次。每次预测使用目标日零时前的 672 行历史数据和当天的五列预报。另用前 60 天训练、预测第 61–90 天，考察训练期较短时的表现。

## 复核选型与抽样不确定性

完成上面的留一站验证后，在仓库根目录执行以下命令。统计程序从 `daily.csv` 读取站日误差。

```powershell
& $pv -I -B -X utf8 .\q3\comparison\statistics_check.py --daily ..\results_steps\compare\daily.csv --out ..\results_steps\statistics
```

| 输出 | 口径 |
|---|---|
| decision.csv | 分站、分季、高误差站日和删段检验结果，以及根据未舍入误差计算的最大后悔值和选型结果 |
| inference.csv | 分季循环抽取 7 日和 14 日块，三站同步，各 10,000 次。列出逐项和 Bonferroni 同时区间 |
| omit.csv | 固定入围方法，依次删去 1 天、连续 7 天、连续 14 天或整月，记录 536 次重新排名的结果 |
| calendar.csv | 同步与分站抽取两种日历，各 10,000 组。三站各 12 例，每季 6 例，站内相隔至少 8 天 |
| calendar_pairs.csv | 同一日历上逐对比较，差值方向为 model 减 ref，单位为百分点 |

7 日和 14 日分块抽样的种子分别为 20260707、20260714，三站同步和分站独立抽样的种子分别为 20260731、20260732。三种训练设置下，七种方法共做 63 项配对比较，留一站验证另计 45 项。

表 15 中，按季更新的 Half 和 Support 保留四位小数后均为 2.5277%。在三种训练设置下，Half 的最大后悔值约为 0.0017716 个百分点。536 次删段检验中，Half、Support、Guard 分别有 366、138、32 次排名第一。

上述结果对应表 15、表 16–17 的总体和分站误差，以及图 7、图 9 中的统计量。[表 12–14 的原始记录](../../experiments/README.md#按报告查结果)来自早期实验。公开验证与教师文件模式见 [Half 评分说明](../submission/README.md)。

## 补充统计检验

从仓库根目录运行 `archived_statistics.py` 即可核对存档。下文分别给出配对区间、残差方向检验和最终选型的复算命令。

```powershell
$pv = (Resolve-Path '.\.venv-pv\Scripts\python.exe').Path
& $pv -I -B -X utf8 .\q3\comparison\archived_statistics.py
```

[核对程序](archived_statistics.py)检查残差方向检验的校正 p 值，用三站等权的日误差计算第 2 轮方法间的差值，并按表 13 的分组汇总 825 个站日的条件风险。程序还核对表 12–14 的数值，其中表 12 的 VP、K 和表 14 的结果取自各轮汇总记录。

### 残差方向与配对区间

报告第 4.11 节分析了按[第 2 轮协议](../../experiments/q3/study_02/protocol.md)修正后的 GLS 预测残差。4–12 月共 275 天，三站按日期配对。[evidence.json](../../experiments/q3/study_02/evidence.json) 保存未舍入的三站平均日误差、配对区间、5,000 个最大绝对统计量和原文件校验值。

- 从年内第 91 天起，**方向检验**将 275 天分为 39 个七日块和最后一个两日块。三站同步翻转每块贡献的符号，全部方向共用一组符号。每次记录标准化统计量绝对值的最大值。对[每个方向](../../experiments/q3/study_02/screen.csv)，统计模拟最大值不小于该方向观测统计量绝对值的次数，将次数加一后除以 5,001，得到校正 p 值。绝对统计量最大的一项为 `state1:lag6_P_26`（T = −2.9583）。三折中的 `state1` 均指预判为强波动的站日。`lag6_P_26` 取本站六天前 06:30 的出力率，时隙从 0 开始编号。最小校正 p 值为 0.732653，23,038 项中无一低于 0.05。检验假设各块之间相关性较弱，且零假设下各块的贡献关于零对称。
- 估计**配对区间**时，在每个季度内循环抽取连续七日块，三站和各方法共享抽取的日期，拼接后各季分别保留 91、92、92 天。种子为 1809，抽取 10,000 次。MC_joint 与 GLS 的 nMAE 差值（前者减后者）为 −0.00079 个百分点，逐项 95% 区间为 [−0.00994, 0.00862] 个百分点。六个主对照另按 Bonferroni 校正，MC_regression 单列为敏感性对照。

以下命令用已保存的日误差重新抽样，核对配对区间。

```powershell
& $pv -I -B -X utf8 .\q3\comparison\archived_statistics.py --bootstrap
```

如需从原始输入重建方向检验，运行 [residual_screen.py](residual_screen.py)。程序分别用截至第 90、181、273 天的数据重新拟合模型，并用各训练期内的外推样本标准化特征。随后以 1801 为种子翻转符号，将 `screen.csv` 和 `maxima.json` 写入新目录，逐项与存档核对。此命令耗时较长。

```powershell
& $pv -I -B -X utf8 .\q3\comparison\residual_screen.py --train ..\Wanxiang_PV_Student\train.csv --out ..\results_stats\screen
```

### 天气类别的信息价值

[第 5 轮站日记录](../../experiments/q3/study_05/risk.csv)取自[联合模型 J 的主分析](../../experiments/q3/study_05/results.json)。`case` 为站号和年内日序，`probability` 是基础后验的最大分量。表 13 列出全部 825 例、低于 0.90 的 24 例和至少 0.99 的 722 例。中间的 79 例也计入总体。

`risk_Median` 表示给定日初信息时的模拟风险，`state_risk` 表示进一步获知天气类别后的模拟风险，单位均为 %。前者减去后者得到 `state_value`。按未舍入值计算，获知天气类别后平均风险下降 0.1042 个百分点。`Median` 是用同一中位数预测与公开真值计算的 nMAE。核对程序汇总已保存的条件风险，积分方法见 [risk5.py](../../experiments/q3/methods/risk5.py)。

### 最终选型的统计量

[第 12 轮站日误差](../../experiments/q3/study_12/daily.csv)按留出站、训练截止日、场站和目标日记录各方法的 nMAE（%）。留一站验证中，C_smooth 一列留空。按季更新、按月更新和固定训练分别比较相同的 549 个站日。

以下命令用已保存的站日误差复算分块区间、最大后悔值、删段排名和模拟日历，再与[选型记录](../../experiments/q3/study_12/results.json)核对。请指定新输出目录。抽样种子与上文一致。

```powershell
& $pv -I -B -X utf8 .\q3\comparison\statistics_check.py --daily .\experiments\q3\study_12\daily.csv --out ..\results_stats\selection
& $pv -I -B -X utf8 .\tests\check_results.py --statistics ..\results_stats\selection
```
