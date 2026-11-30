"""Tests for Part 0."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # exercises/utils.py

import utils  # noqa: E402
from tfs.model import Config, TabPFNFromScratch, count_params  # noqa: E402
from utils import ok  # noqa: E402


def test_params_per_block(fn):
    got = fn(192, 4)
    assert isinstance(got, int), f"return a Python int, got {type(got).__name__}"
    assert got == 589_824, (f"params_per_block(192, 4) = {got:,}, expected 589,824 "
                            "(2 attentions x 4 matrices of 192x192, plus 2 MLP matrices of 192x768)")
    assert fn(96, 4) == 8 * 96 ** 2 + 2 * 96 * 384, "check the MLP term for a different E"
    assert fn(64, 2) == 8 * 64 ** 2 + 2 * 64 * 128, "nhid_factor must scale the MLP term"
    ok("0.2a params_per_block")


def test_total_params(fn):
    ck = utils.load_ckpt()
    n = sum(v.numel() for v in ck["state_dict"].values())
    got = fn(ck["config"])
    assert got == n, f"total_params(config) = {got:,} but the checkpoint holds {n:,} parameters (off by {got - n:+,})"
    mini = dict(emsize=96, nlayers=6, nhid_factor=4, features_per_group=2, max_num_classes=10)
    real = count_params(TabPFNFromScratch(Config(emsize=96, nlayers=6, nhead=4, n_out=10)))
    assert fn(mini) == real, f"for the mini config you predict {fn(mini):,} but the model has {real:,}"
    ok(f"0.2 total_params: {got:,} parameters, matches the checkpoint and the mini model ({real:,})")
