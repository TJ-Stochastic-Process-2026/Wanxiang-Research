"""在仓库根目录运行 python -I -B -m unittest discover -s tests，无需课程数据。"""
import ast
import hashlib
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "experiments/q3"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Submission(unittest.TestCase):
    def test_driver_and_half(self):
        folder = ROOT / "q3" / "submission"
        self.assertEqual(digest(folder / "run.py"),
                         "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d")
        files = sorted(folder.glob("*.py"), key=lambda path: path.name)
        self.assertEqual(len(files), 13)
        data = "".join(f"{f.name} {digest(f)}\n" for f in files)
        self.assertEqual(hashlib.sha256(data.encode()).hexdigest(),
                         "d3ad59dea398499744a1c93e3899040f21a11b792c2244931b40b28e88198c85")
        tree = ast.parse((folder / "solution.py").read_bytes())
        names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        names.update(a.asname or a.name for n in tree.body if isinstance(n, ast.ImportFrom)
                     for a in n.names)
        self.assertTrue({"fit", "predict"} <= names)

    def test_records(self):
        for stage in range(1, 13):
            folder = HISTORY / f"study_{stage:02d}"
            with self.subTest(stage=stage):
                self.assertTrue((folder / "protocol.md").stat().st_size)
                self.assertTrue(json.loads((folder / "results.json").read_text(encoding="utf-8")))
        final = json.loads((HISTORY / "study_12/results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(final["decision"]), 7)
        self.assertEqual(len(final["omit"]), 536)
        self.assertEqual(len(final["inference"]), 216)

    def test_local_links(self):
        for path in [ROOT / "README.md", *ROOT.glob("q*/README.md"),
                     *(ROOT / "q3").glob("*/README.md"),
                     *(ROOT / "experiments").rglob("*.md")]:
            links = re.findall(r"\]\(([^)\n]+)\)", path.read_text(encoding="utf-8-sig"))
            for link in links:
                if link.startswith(("https://", "http://", "#")):
                    continue
                target = (path.parent / link.split("#", 1)[0]).resolve()
                self.assertTrue(target.is_relative_to(ROOT) and target.exists(), (path, link))


if __name__ == "__main__":
    unittest.main()
