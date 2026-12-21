# 第三题　次日光伏功率预测

**评分时请保留 [submission/](submission/README.md) 下的全部 13 个 Python 文件。** 教师提供的 [run.py](submission/run.py) 调用 [solution.py](submission/solution.py) 中的 `fit` 和 `predict`。Half 根据同站过去七天的 672 行历史数据和次日 96 行气象预报，按预报顺序返回 96 个功率值。

| 目录 | 用途 | 报告位置 |
|---|---|---|
| [submission](submission/README.md) | Half 依赖、公开验证与教师文件模式 | 第 5.2 节、表 18 |
| [study](study/README.md) | 气象统计、隐状态分析、原版基线与近邻法三折验证 | 表 4–10 |
| [supplement](supplement/README.md) | 六折验证、敏感性与消融实验 | 第 4.8 节、表 11 |
| [历轮实验](../experiments/README.md#按报告查结果) | 六种方法比较、条件风险估计、功率中位数与留一站验证 | 表 12–14 |
| [comparison](comparison/README.md) | 七种方法的滚动比较、留一站验证、置信区间与模型选择 | 表 15–17 |

各目录中的分步命令均从仓库根目录执行。统一复算三题时，按[仓库首页](../README.md)准备环境并运行 [reproduce.py](../reproduce.py)。早期实验用学生包中的 `solution.py` 复算原版岭回归，请将学生包和本组的 Half 分开存放。

[算法与选择依据](../experiments/q3/half.md) · [历轮研究记录与协议](../experiments/README.md) · [最终选型](../experiments/q3/study_12/README.md)
