"""
Runs every part's generated files the way a learner would, from inside the part directory.

* solutions.py must run top to bottom (the tests.py checks are called inside it, so any failing
  test raises and fails the run).
* exercises.py must run until the first unimplemented stub, and fail THERE with NotImplementedError
  (not with an ImportError / SyntaxError / NameError, which would be a broken exercise file).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
PARTS = sorted(p for p in HERE.glob("part*") if (p / "master.py").exists())
ENV = {**os.environ, "MPLBACKEND": "Agg", "PYTHONHASHSEED": "0"}


def run(part, script, timeout=1800):
    return subprocess.run([sys.executable, script], cwd=part, env=ENV, capture_output=True, text=True,
                          timeout=timeout)


@pytest.mark.parametrize("part", PARTS, ids=lambda p: p.name)
def test_solutions_run(part):
    r = run(part, "solutions.py")
    assert r.returncode == 0, f"{part.name}/solutions.py failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"


@pytest.mark.parametrize("part", PARTS, ids=lambda p: p.name)
def test_exercises_fail_at_first_stub(part):
    r = run(part, "exercises.py")
    assert r.returncode != 0, f"{part.name}/exercises.py ran to the end with every stub unimplemented?!"
    last = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
    assert last.startswith("NotImplementedError"), (
        f"{part.name}/exercises.py should stop at a stub with NotImplementedError, but ended with:\n{r.stderr[-3000:]}")
