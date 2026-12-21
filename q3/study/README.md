# 第三题　历史天气分析与三折开发验证

报告第 4.1–4.7 节的历史天气分析、三折验证和基线比较可在本目录复算。第 4.8 节见[六折补充实验](../supplement/README.md)，教师文件模式见 [Half 评分说明](../submission/README.md)。

## 运行方法

以下 PowerShell 命令从研究仓库根目录执行。`$student` 指向课程学生包解压目录，直接包含原始 `train.csv`、`run.py` 和原版 `solution.py`。程序核验三者的 SHA-256。`--out` 指向学生包和源码目录外尚不存在的新目录。

```powershell
$student = (Resolve-Path '..\Wanxiang_PV_Student').Path
py -3.11 -m venv .venv-study
$study = '.\.venv-study\Scripts\python.exe'
& $study -m pip install --only-binary=:all: -r .\q3\study\requirements.txt
& $study -m pip check
& $study -I -B -X utf8 .\q3\study\replay.py --student $student --out ..\results_steps\study
```

实验环境为 Windows 11 x64、CPython 3.11.14，数值计算使用单线程 CPU。离线安装时，提前备齐 wheel 文件，在 `pip install` 后加 `--no-index --find-links ..\wheels`。保留 `-I -B`，省略会关闭断言检查的 `-O`。输出含训练数据片段和逐点预测。

## 从报告定位结果

以下路径均相对于 `--out` 指定的目录。`manifest.json` 记录依赖版本、各阶段用时，以及输入、源码和输出文件的 SHA-256 校验值。这里的 `solution` 指学生包原版岭回归，`C_smooth` 是三折研究后在封存期选出的近邻模型。

| 报告位置 | 实现或配置 | 核对文件 |
|---|---|---|
| 表 4–6、图 3、式（5）至（7） | `history.json`、`profile_weather.py`、`latent.py`、`sensitivity.py` | `history/stats/` 的 sites、serial、acf、bins，`history/diagnostics/` 的 calibration、thermal，`history/latent/` 的 summary、density、starts、states、transitions、parameters.json |
| 表 7、式（9）至（11） | `solar.py` 的预报坐标、加权中位数和站内响应 | `development/training.json` |
| 表 8–9、式（8） | `development.json`、`development.py`、`engine.py`、`weather_states.py`、`assess_development.py` | `development/` 的 calendar、inner、outer、ghi_mae，`development/analysis/` 的 summary、contrasts |
| 表 10 | `validation.json`、`infer.py`、`assess.py` | `sealed/` 的 calendar、predictions、summary、daily、cases、stress，`analysis/` 的 contrasts、stress、sensitivity、groups、failures、weather、hourly |
| 第 4.7 节及表 18 的早期对照 | `assess.py`、`shift.py` | `analysis/cross_period.csv`，`risk/` 的 periods、period_means、weather_cases |

## 时间划分与随机种子

历史统计覆盖 2025 年上半年。历史天气 HMM 用 1–4 月数据拟合，从收敛的结果中选择训练对数似然最高的一组参数，再用 5–6 月数据评估次日天气统计量的预测密度。初始化种子为 2026、3407、2027、2031、2037。月内置换种子为 2026，区块重采样种子为 3407，详见 `history.json`。

用于功率预测的 HMM 见 `weather_states.py`。每折分别为各站拟合模型，先剔除任一状态有效占用不足一天的结果，再按训练对数似然选取参数。迭代次数和收敛情况保存在 `development/training.json`。每个样本从该站的初始状态分布出发，按设定的历史天数逐日更新状态概率。目标日的发射概率密度由预报辐照度的水平和波动两项特征计算。

三折训练都从 1 月 1 日开始，分别截至 6 月 30 日、8 月 1 日和 9 月 2 日。每折在训练期末安排三轮各 24 天的内层验证，再用训练结束后的 32 天做外层验证。预测型 HMM 和残差树使用 2026、3407、2027 三个种子。

`development.py` 逐折拟合模型并生成预测。内层验证结果保存在 `development/inner.csv`。外层预测沿用 `development.json` 中 `historical_policy` 记录的模型、组合权重和分组阈值。

封存验证、模拟盲测和默认验证分别按各自的训练截止日拟合模型。每例用同站七天历史和次日预报预测，随后按目标日实测功率评分。封存期比较三种候选方法、两项基线和十二项对照，并考察六种单因素扰动。主比较按目标日配对三站结果，以连续两个目标日为一块，循环抽样 10,000 次，种子为 3407。

| 评测 | 训练截止 | 目标日数 | C_smooth 三站平均 nMAE |
|---|---|---:|---:|
| 三折开发 | 6 月 30 日、8 月 1 日、9 月 2 日 | 12 | 2.7589% |
| 封存选择 | 10 月 4 日 | 7 | 2.0058% |
| 模拟盲测 | 9 月 26 日 | 12 | 2.0891% |
| 默认验证 | 11 月 29 日 | 4 | 2.0622% |

模拟盲测的 12 个目标日中，1 天与开发期重合，7 天与封存期重合，4 天与默认验证重合。封存期选出的近邻模型为 C_smooth。12 月默认验证中，原版岭回归的 nMAE 为 1.8383%，低于 C_smooth 的 2.0622%。
