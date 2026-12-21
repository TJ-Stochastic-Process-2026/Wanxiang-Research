# 第三题　用 Half 预测次日光伏功率

评分时请保留本目录的全部 13 个 Python 文件。教师提供的 [run.py](run.py) 从当前工作目录读取 `train.csv`，从脚本所在目录导入 [solution.py](solution.py)。

## 环境

在仓库根目录打开 PowerShell。复现环境为 Windows x64、CPython 3.12.14 和 CPU。依赖清单列出 10 个直接和间接依赖的版本及安装包的 SHA-256 校验值。

```powershell
py -3.12 -m venv .venv-pv
$pv = (Resolve-Path '.\.venv-pv\Scripts\python.exe').Path
& $pv -m pip install --only-binary=:all: --require-hashes -r .\q3\submission\requirements.txt
& $pv -m pip check
```

## 准备运行目录

将学生包解压到仓库同级的 `Wanxiang_PV_Student` 目录。以下命令从该目录复制 `train.csv` 到运行目录，学生包中的原版 `solution.py` 留作岭回归对照。请在同一 PowerShell 窗口中继续运行公开验证或教师文件模式。

```powershell
$driver = (Resolve-Path '.\q3\submission\run.py').Path
$student = (Resolve-Path '..\Wanxiang_PV_Student').Path
$run = New-Item -ItemType Directory -Path '..\results_driver' -ErrorAction Stop
Copy-Item -LiteralPath (Join-Path $student 'train.csv') -Destination $run.FullName
```

本例使用独立的 `..\results_driver`，与[三题统一复算](../../README.md)的输出分开。再次准备时请换用新目录名。

## 公开末段验证

```powershell
Push-Location -LiteralPath $run.FullName
try {
    & $pv -E -s -B -X utf8 $driver
} finally {
    Pop-Location
}
```

程序从每个场站最后 32 天的数据中取 4 例，共 12 例。输出中的 `SeasonalNaive` 为昨日同刻法，nMAE 为 2.4727%。`solution` 为 Half，nMAE 为 1.2144%。原版岭回归的复算步骤见[三折研究与基线复算](../study/README.md)。

## 教师文件模式

在仓库同级的 `input/` 目录中放入 `history.csv` 和 `forecast.csv`。程序按 `case_id` 配对两份文件中的历史数据和预报，将结果写入 `../results_driver/submission.csv`。保留多次运行的结果时，请分别指定输出文件名。

```powershell
$inputs = (Resolve-Path '..\input').Path
Push-Location -LiteralPath $run.FullName
try {
    & $pv -E -s -B -X utf8 $driver $inputs '.\submission.csv'
} finally {
    Pop-Location
}
```

结果文件的列为 `case_id,time,prediction_mw`。原版 `run.py` 的 SHA-256 为 `707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d`。

报告第 5.2 节采用独立运行目录。将 13 个 Python 文件和 `train.csv` 放在同一新目录，进入该目录后用已安装依赖的解释器运行报告中的命令。第二条命令中的 `../input` 指向该目录的同级文件夹。

## 输入与输出

每轮运行 Half 时，`run.py` 先调用一次 `solution.fit(train)`，再逐例调用 `predict`。每例包含同站过去七天的 672 行观测与预报，以及目标日的 96 行预报（`site,time,capacity_mw,nwp_ghi,nwp_temp`）。数据按当地时间升序排列，间隔 15 分钟。`predict` 按预报顺序返回 96 个有限功率值（MW），夜间时点也计入误差。

## 算法

`solution.py` 从 `sixth.py` 导入 `fit`。模型用传入的训练数据估计日照、气象和功率参数，用三分量高斯混合模型划分天气类别（随机种子 17，初始化 10 次）。晴稳日的修正系数由训练期内向前滚动预测的残差估计。

`tenth.endpoint` 根据日初可用的信息计算天气状态的后验概率。若基础后验的最大值低于 0.90，Support 按历史状态转移次数调整天气概率（`eighth.py`）。Guard 在此基础上调整强波动天气的赔率（`ninth.py`）。`sixth.solve` 根据两组概率分别混合各类天气下的功率分布，逐时隙求中位数。

当最大值达到或超过 0.90 时，Support 和 Guard 都采用该样本的 AllM 预测。Half 将两组预测换算为 MW，逐时隙取算术平均。

评分模型使用三个场站的训练数据。跨场站预测的检验方法见[留一站验证](../comparison/README.md)。
