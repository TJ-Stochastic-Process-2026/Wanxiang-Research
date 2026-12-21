# 第三题的外部方案与本组工作

报告第 4.9.1 节所述的四套程序来自 2026 年 12 月 20 日收到的《第三题独立审查材料.zip》。随包说明为《光伏模拟数据生成机制辨识.pdf》。材料未提供可核实的作者署名和公开发布地址，以下用原文件名、包内程序和文件摘要标识来源。教师提供的学生包另用于定义输入、评分和原版基线。

## 沿用的方法

| 原实验包 | 主要参考程序 | 借鉴内容与对应实现 |
|---|---|---|
| 光伏生成机制复核与预测实验.zip | `solar_identification.py`、`cloud.py`、`power.py` | 从日照包络构造云量代理，以辐照和温度估计功率。见 [sun.py](../../q3/submission/sun.py) 和 [power.py](../../q3/submission/power.py) |
| 强波动天气_联合建模与回测.zip | `shared.py`、`solution.py` | 对实测与预报扰动联合建模，用协方差进行条件估计和广义最小二乘校正。见 [joint.py](../../q3/submission/joint.py) |
| 光伏条件采样与贝叶斯风险估计.zip | `mc.py` | 给定预报路径模拟功率分布，以逐时隙中位数决策并估计条件风险。见 [causal.py](../../q3/submission/causal.py) 和 [risk5.py](methods/risk5.py) |
| 光伏残差审计与组合修正.zip | `scan.py`、`combo/solution.py` | 检验残差符号与日初特征的关联，考察温度及晴稳日波动修正。见 [residual_fixed.py](methods/residual_fixed.py) 和 [方向检验](../../q3/comparison/residual_screen.py) |

## 本组工作

**复核与修正。** [第 1 轮](study_01/results.json)逐项复核外部程序，84 项平均误差中有 77 项与原记录一致到四位小数。7 月 1 日和 10 月 1 日在相邻两季各计算一次，涉及六个重复修正的站日。部分参数还使用了预测时尚未观测到的日期。[第 2 轮](study_02/protocol.md)将三个预测区间改为年内第 91–181、182–273、274–365 天。各次只用此前的训练数据重估参数，用训练期内的外推样本估计残差关系和标准化尺度。报告第 4.11 节引用修正后的[统计检验](../../q3/comparison/README.md#补充统计检验)。

**模型设计与选择。** 本组先以 [C_smooth](../../q3/study/smooth.py) 建立近邻对照，再考察天气判断不确定时怎样利用本站的转移记录。留站结果显示，直接校正功率水平的收益难以迁移。[Support](../../q3/submission/eighth.py) 随有效转移数 `n` 调整权重 `n/(n+6)`，[Guard](../../q3/submission/ninth.py) 进一步调整强波动类赔率。两支在 549 个站日中仅有 19 个站日给出不同预测。[Half](../../q3/submission/tenth.py) 取两支功率的等权平均，降低错选一支时的损失。[最终选型](study_12/README.md)比较合格方法在按季、按月和固定训练三种设置下的最大后悔值。Half 在这一准则下入选，按季留站时 Combo 误差更低。

<details>
<summary>原始文件 SHA-256</summary>

```text
00e6b7b347eb63f5de2ed94fef4a8d5dfc7c4ec53aa7c9fa333a467cb0473d7e  第三题独立审查材料.zip
21bb725ace7012e9dd045d69f0af35bb3ade4b063c4295959a0347916f53e9bd  光伏条件采样与贝叶斯风险估计.zip
3c0f0cc86d98ab3f29cd129f05d143f5943806311f6d0195dafa76dbd0837350  光伏残差审计与组合修正.zip
dfbe746e663eccc37ad5bf596ed2d66c87aa6b78b4a3428142c43cf8c61d24bc  光伏生成机制复核与预测实验.zip
1bbb02d1e885080591cc70de74248211ec8ccd21ba1bb58933cc5942cae785fb  强波动天气_联合建模与回测.zip
bef59e1c90d02a44f726e003a5cdd8491d78e450e5a0307c4396d092b0d8ca99  光伏模拟数据生成机制辨识.pdf
```

</details>
