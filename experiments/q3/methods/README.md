# 第三题各轮候选方法的源码

第 1 轮复查外部实验包。下表列出第 2–12 轮各方法的预测入口，研究结果见[实验索引](../../README.md#第三题研究过程)。同名方法按轮次查找，例如第 7 轮和第 8 轮的 Level 分别对应 `Level7.py` 和 `Level8.py`。评分使用 [Half](../../../q3/submission/solution.py)，七种方法的统一复算见[比较程序](../../../q3/comparison/README.md)。

| 轮次 | 原始记录 | 预测入口 |
|---|---|---|
| 2 | [协议](../study_02/protocol.md) · [结果](../study_02/results.json) | [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [MC_joint](MC_joint.py) · [MC_regression](MC_regression.py) |
| 3 | [协议](../study_03/protocol.md) · [结果](../study_03/results.json) | [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [SVP](SVP.py) |
| 4 | [协议](../study_04/protocol.md) · [结果](../study_04/results.json) | [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [K](K.py) · [VP](../../../q3/comparison/VP.py) |
| 5 | [协议](../study_05/protocol.md) · [结果](../study_05/results.json) | [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [J](J.py) · [VP](../../../q3/comparison/VP.py) |
| 6 | [协议](../study_06/protocol.md) · [结果](../study_06/results.json) | [Combo](../../../q3/comparison/Combo.py) · [FM](FM.py) · [GLS](../../../q3/comparison/GLS.py) · [VP](../../../q3/comparison/VP.py) |
| 7 | [协议](../study_07/protocol.md) · [结果](../study_07/results.json) | [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [Level](Level7.py) · [M](M.py) · [Soft](Soft.py) · [VP](../../../q3/comparison/VP.py) |
| 8 | [协议](../study_08/protocol.md) · [结果](../study_08/results.json) | [AllM](AllM.py) · [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [Level](Level8.py) · [Overlay](Overlay.py) · [Support](../../../q3/comparison/Support.py) · [VP](../../../q3/comparison/VP.py) |
| 9 | [协议](../study_09/protocol.md) · [结果](../study_09/results.json) | [AllM](AllM.py) · [Combo](../../../q3/comparison/Combo.py) · [Gain](Gain.py) · [GLS](../../../q3/comparison/GLS.py) · [Guard](../../../q3/comparison/Guard.py) · [Joint](JointGain.py) · [Support](../../../q3/comparison/Support.py) · [VP](../../../q3/comparison/VP.py) |
| 10 | [协议](../study_10/protocol.md) · [结果](../study_10/results.json) | [AllM](AllM.py) · [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [Guard](../../../q3/comparison/Guard.py) · [Half](../../../q3/submission/solution.py) · [Hedge](Hedge.py) · [PathPick](PathPick.py) · [Recall](Recall.py) · [Support](../../../q3/comparison/Support.py) · [VP](../../../q3/comparison/VP.py) |
| 11 | [协议](../study_11/protocol.md) · [结果](../study_11/results.json) | [AllM](AllM.py) · [Analog](Analog.py) · [Bias](Bias.py) · [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [Guard](../../../q3/comparison/Guard.py) · [Half](../../../q3/submission/solution.py) · [Profile](Profile.py) · [Support](../../../q3/comparison/Support.py) · [VP](../../../q3/comparison/VP.py) |
| 12 | [协议](../study_12/protocol.md) · [结果](../study_12/results.json) | [C_smooth](../../../q3/study/smooth.py) · [Combo](../../../q3/comparison/Combo.py) · [GLS](../../../q3/comparison/GLS.py) · [Guard](../../../q3/comparison/Guard.py) · [Half](../../../q3/submission/solution.py) · [Support](../../../q3/comparison/Support.py) · [VP](../../../q3/comparison/VP.py) |

部分候选方法调用[评分模块](../../../q3/submission/)中的函数。C_smooth 的实现见[近邻模型](../../../q3/study/)。复算时使用各题说明中的运行入口，训练日期和留出场站按对应轮次的协议确定。
