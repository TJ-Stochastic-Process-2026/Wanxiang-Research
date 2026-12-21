"""Read only the original course files of the version used by this study."""
import hashlib
from pathlib import Path
import sys

HASHES = {
    "run.py": "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d",
    "solution.py": "b0d1d43c5f93d89425060781daf8e2bebc9d7556c1c18e1bd5977b2adeff6991",
    "train.csv": "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a",
}


def checked(folder, name):
    payload = (folder / name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != HASHES[name]:
        raise ValueError(f"Expected the original student package: {name}")
    return payload


def load_driver(student, out):
    # Do not add the student directory (or any of its cached files) to sys.path.
    target = out / "baseline_code"
    target.mkdir()
    for name in ("run.py", "solution.py"):
        (target / name).write_bytes(checked(student, name))
    sys.path.insert(0, str(target))
    try:
        import run
        assert Path(run.__file__).resolve() == target / "run.py"
        assert Path(run.solution.__file__).resolve() == target / "solution.py"
        return run
    finally:
        sys.path.pop(0)
