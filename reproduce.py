"""用三套独立环境复算报告中的固定比较。各分题的命令和结果见相应 README。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FLAGS = ["-I", "-B", "-X", "utf8", "-u"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wanxiang", type=Path, default=ROOT.parent / "Wanxiang")
    parser.add_argument("--student", type=Path, default=ROOT.parent / "Wanxiang_PV_Student")
    parser.add_argument("--out", type=Path, default=ROOT.parent / "results")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=4,
                        help="滚动评测或七法比较的进程数")
    parser.add_argument("--parallel", action="store_true", help="并行运行三个环境的复算任务")
    for name in ("rolling", "study", "pv"):
        entry = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        parser.add_argument(f"--{name}-python", type=Path, default=ROOT / f".venv-{name}" / entry)
    args = parser.parse_args()
    roll, study, pv = (p.absolute() for p in (args.rolling_python, args.study_python, args.pv_python))
    official, student, out = (p.resolve() for p in (args.wanxiang, args.student, args.out))
    for path in (roll, study, pv, official / "packages/energy-expert/dataset/PVOD/station00.csv",
                 student / "train.csv", student / "run.py", student / "solution.py"):
        if not path.is_file():
            parser.error(f"找不到 {path}，请按 README 准备输入或指定路径")
    if out.exists() or any(out.is_relative_to(p) for p in (ROOT, official, student)):
        parser.error("--out 请指定仓库和学生包以外尚不存在的目录")
    out.mkdir(parents=True)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    env.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(out / "mpl"), NUMBA_CACHE_DIR=str(out / "numba"))

    def run(label, python, script, *options, cwd=ROOT, flags=FLAGS):
        log = out / (label + ".log")
        print(f"运行 {script}  →  {log}", flush=True)
        with log.open("xb") as stream:
            result = subprocess.run([python, *flags, ROOT / script, *options], cwd=cwd, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"{label} 退出码 {result.returncode}，详见 {log}")
        if label in ("driver", "check"):
            print(log.read_text(encoding="utf-8").rstrip(), flush=True)

    def station():
        run("rolling", roll, "q1_q2/replay.py", "--wanxiang", official, "--out", out / "rolling",
            "--inner", "--jobs", str(args.jobs))

    def analogs():
        run("study", study, "q3/study/replay.py", "--student", student, "--out", out / "study")
        run("extra", study, "q3/supplement/replay.py", "--student", student, "--out", out / "extra",
            "--reference", out / "study/development/outer.csv", "--check-driver")

    def forecast():
        run("compare", pv, "q3/comparison/replay.py", "--train", student / "train.csv",
            "--out", out / "compare", "--transfer", "--jobs", str(args.jobs))
        run("statistics", pv, "q3/comparison/statistics_check.py", "--daily", out / "compare/daily.csv",
            "--out", out / "statistics")
        # 原版驱动从工作目录读训练表，从脚本目录导入本组的 solution.py。
        driver = out / "driver"
        driver.mkdir()
        shutil.copyfile(student / "train.csv", driver / "train.csv")
        run("driver", pv, "q3/submission/run.py", cwd=driver, flags=["-E", "-s", "-B", "-X", "utf8"])

    with ThreadPoolExecutor(max_workers=3 if args.parallel else 1) as pool:
        for future in [pool.submit(job) for job in (station, analogs, forecast)]:
            future.result()
    run("check", sys.executable, "tests/check_results.py", "--rolling", out / "rolling",
        "--study", out / "study", "--extra", out / "extra", "--comparison", out / "compare",
        "--statistics", out / "statistics", "--driver", out / "driver.log")
    print("三题固定配置复算和结果核对通过。")


if __name__ == "__main__":
    main()
