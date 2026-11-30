"""Tests for the bonus part."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # exercises/utils.py

import numpy as np  # noqa: E402

from utils import ok  # noqa: E402


def test_walk_forward(fn):
    n = 103
    X = np.arange(n, dtype=float)[:, None]        # the feature IS the row index, so the fake model can check for leaks
    y = np.arange(n, dtype=float)
    calls = []

    def spy(Xtr, ytr, Xte):
        calls.append((Xtr[:, 0].copy(), Xte[:, 0].copy()))
        assert len(Xtr) == len(ytr), "Xtr and ytr must have the same rows"
        assert Xtr[:, 0].max() < Xte[:, 0].min(), (f"LEAK: training rows up to {int(Xtr[:, 0].max())} used to predict rows from "
                                                   f"{int(Xte[:, 0].min())}: only rows strictly before the origin may be in the context")
        return Xte[:, 0] * 10

    pred, idx = fn(X, y, spy, start=40, step=25)
    assert np.array_equal(idx, np.arange(40, n)), f"every row from `start` on must be predicted exactly once, in order; got idx {idx[:5]}...{idx[-3:]}"
    assert np.array_equal(pred, idx * 10.0), "predictions must line up with their row indices"
    assert [len(te) for _, te in calls] == [25, 25, 13], f"test blocks of `step` rows (last one shorter); got {[len(te) for _, te in calls]}"
    assert all(len(tr) == t for (tr, _), t in zip(calls, (40, 65, 90))), "without `window`, train on ALL rows before the origin"
    calls.clear()
    fn(X, y, spy, start=40, step=25, window=30)
    assert all(len(tr) == 30 and tr[-1] == t - 1 for (tr, _), t in zip(calls, (40, 65, 90))), "with `window`, train on exactly the last `window` rows before the origin"
    ok("B.1 walk_forward: no leaks, correct blocks and windows")
