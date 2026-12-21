# 实验索引

[报告 PDF](../report/光伏功率的滚动评测与次日预测.pdf) · [图表源文件](../report/source/) · [Half 的算法与选择依据](q3/half.md) · [最终选型记录](q3/study_12/README.md)

[外部方案与本组工作](q3/sources.md) · [补充统计检验](../q3/comparison/README.md#补充统计检验)

## 按报告查结果

| 报告位置 | 研究内容 | 记录与复算入口 |
|---|---|---|
| 表 1–2、图 1 | 第一题的滚动划分、验证排名和同一窗口的预测曲线 | [排名与测试误差](q1/station00.json) · [路线 B](../q1_q2/README.md) |
| 表 3、图 2 | 第二题的四种方法比较、场景差异和典型误差 | [分组、配对与多种子结果](q2/station00.json) · [场景划分](../q1_q2/README.md#预测与分组) |
| 表 4–10 | 三站统计、隐状态分析、近邻法与基线 | [分析配置](q3/phase3.json) · [分期结果](q3/analogs.json) · [三折与封存验证](../q3/study/README.md) |
| 表 11、图 4 | 参数敏感性、消融与跨时段验证 | [六折结果](q3/analogs.json) · [补充实验](../q3/supplement/README.md) |
| [表 12](../report/source/table_12.csv) | 同一批站日上的六种预测方法 | [第 2 轮](q3/study_02/results.json) · [第 4 轮](q3/study_04/results.json) |
| 第 4.11 节 | GLS 残差的 23,038 项方向检验与 MC_joint 配对区间 | [方向表](q3/study_02/screen.csv) · [最大统计量和日损失](q3/study_02/evidence.json) · [复算](../q3/comparison/README.md#残差方向与配对区间) |
| [表 13](../report/source/table_13.csv) | 联合模型下，已知天气类别时的条件风险 | [第 5 轮](q3/study_05/results.json) · [825 例条件风险](q3/study_05/risk.csv) · [分组依据](../q3/comparison/README.md#天气类别的信息价值) |
| [表 14](../report/source/table_14.csv) | 功率中位数与留一站验证 | [第 8 轮](q3/study_08/results.json) |
| 第 4.16 节 | 按季训练的昨日同刻法与学生包岭回归 | [549 个站日的两项基线与季度汇总](../report/source/quarter_baselines.json) |
| 表 15–17、图 6–9 | 七种方法的滚动比较、选型与泛化风险 | [第 12 轮](q3/study_12/results.json) · [站日损失](q3/study_12/daily.csv) · [复算七种方法](../q3/comparison/README.md) · [选型复核](../q3/comparison/README.md#最终选型的统计量) |
| [表 18](../report/source/table_18.csv) | 公开末段 12 例 | [昨日同刻与 Half](../q3/submission/README.md) · [原版回归与 C_smooth](../q3/study/README.md) |

[统一入口](../reproduce.py)按固定配置复算各题，核对项目见[结果检查程序](../tests/check_results.py)。表 12–14 沿用相应轮次的实验记录，可从上表查看当时的候选方法、风险模拟和比较结果。

## 历史冻结协议

第 1–12 轮的 `protocol.md` 保留各轮实验开始前确定的方案。每份协议的 SHA-256 校验值见同目录 `results.json` 的 `protocol_sha256` 字段。协议中的目录、提交包和推荐方案沿用当时的名称。`inputs.json`、`freeze.json` 等清单随原始运行记录保存在本地。四个外部实验包的来源和 SHA-256 校验值见[来源说明](q3/sources.md)。

下表按轮次列出协议和结果。复算路径以[仓库首页](../README.md)为准。[第 12 轮](q3/study_12/README.md)选定的评分模型为 [Half](../q3/submission/README.md)。

## 第三题研究过程

[初始假设](q3/hypotheses.md) · [按轮次查候选源码](q3/methods/README.md) · [最终评分程序](../q3/submission/README.md)

第 2–6 轮主要比较 2025 年 4–12 月的 825 个站日，第 7–12 轮主要比较 4–9 月的 549 个站日。两个时段的季节构成不同，比较模型时以同一批站日、同一训练设置下的误差为准。

| 轮次 | 研究问题与主要发现 | 原始记录 |
|---|---|---|
| 1 | 复查四个外部实验包。84 项平均误差中有 77 项在保留四位小数后与原记录一致。季度边界重复修正和时间信息泄露影响了比较。 | [协议](q3/study_01/protocol.md) · [结果](q3/study_01/results.json) |
| 2 | 按训练前缀重估参数，季度间不再重复修正。Combo 比 GLS 的平均误差略低，改善集中在 A 站。 | [协议](q3/study_02/protocol.md) · [结果](q3/study_02/results.json) |
| 3 | 修正高置信度天气误判后，SVP 在 A 站的误差下降，在 B、C 站上升。去掉个别日期后，SVP 与 Combo 的排名发生变化。 | [协议](q3/study_03/protocol.md) · [结果](q3/study_03/results.json) |
| 4 | 在强波动天气下分离日偏移和局部扰动。K 的平均误差仍高于 VP 和 Combo。 | [协议](q3/study_04/protocol.md) · [结果](q3/study_04/results.json) |
| 5 | 在联合模型的模拟中，已知天气类别带来的风险降幅在低置信度组（24 个站日）较大。 | [协议](q3/study_05/protocol.md) · [结果](q3/study_05/results.json) |
| 6 | 用全天预报路径更新天气概率。FM 在 24 例中改善了 14 例，另外 10 例的损失使总体误差上升。 | [协议](q3/study_06/protocol.md) · [结果](q3/study_06/results.json) |
| 7 | 比较 M、Soft 和 Level。Level 在三站训练时优于 VP，留出目标站后优势消失。 | [协议](q3/study_07/protocol.md) · [结果](q3/study_07/results.json) |
| 8 | AllM 逐时隙求功率中位数。Support 根据历史转移次数调整 Level 的权重，留一站验证的误差低于直接使用 Level。 | [协议](q3/study_08/protocol.md) · [结果](q3/study_08/results.json) |
| 9 | 调整强波动天气概率后，Guard 比 Support 降低了 B 站误差，三站平均误差却略有上升。 | [协议](q3/study_09/protocol.md) · [结果](q3/study_09/results.json) |
| 10 | Support 和 Guard 只在 19 个站日有分歧。PathPick 有 12 次选中了误差较小的方法，平均误差仍高于等权平均的 Half。 | [协议](q3/study_10/protocol.md) · [结果](q3/study_10/results.json) |
| 11 | 在Support 和 Guard 预测相同的 530 个站日中，相似日残差未能稳定指示共同偏差的方向。 | [协议](q3/study_11/protocol.md) · [结果](q3/study_11/results.json) |
| 12 | 七种方法中，Half 在按季、按月和固定训练三种设置下的最大后悔值最小。按季更新并留出一个场站时，Combo 的平均误差更低。 | [协议](q3/study_12/protocol.md) · [结果](q3/study_12/results.json) |

各轮 `results.json` 的 `scores` 保存未舍入的汇总结果，第 3–12 轮的 `inference` 保存配对比较的区间估计。第 12 轮的 `decision`、`tails`、`omit` 和 `calendar` 分别记录模型选择、高误差站日、删段检验和模拟日历。`source` 给出原始结果文件的路径。
