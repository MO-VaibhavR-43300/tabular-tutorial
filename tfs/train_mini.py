"""
Produce the Part 3 mini checkpoint: a 0.93M-parameter TabPFN pretrained on our SCM prior (tfs/prior.py).

    python -m tfs.train_mini [steps]     # default 3000 steps (~15 min on an M-series GPU), fixed seeds

Writes weights/our_mini_tabpfn.pt (gitignored). Same recipe as lesson 03 part B.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from tfs.model import Config, TabPFNFromScratch, count_params
from tfs.prior import get_batch
from tfs.train import pick_device, train

MINI_CONFIG = dict(emsize=96, nlayers=6, nhead=4, n_out=10)
OUT = Path(__file__).resolve().parents[1] / "weights" / "our_mini_tabpfn.pt"


def main(steps=3000, seed=0, out=OUT):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    cfg = Config(**MINI_CONFIG)
    model = TabPFNFromScratch(cfg)
    print(f"mini model: {count_params(model):,} params; {steps} steps on the SCM prior, seed {seed}", flush=True)
    t = time.time()
    train(model, lambda: get_batch(rng, batch_size=32, n_rows=256, max_features=12),
          steps=steps, lr=5e-4, device=pick_device(), log_every=max(1, steps // 10))
    out.parent.mkdir(exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": model.cpu().state_dict(), "steps": steps, "seed": seed}, out)
    print(f"saved {out} ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3000)
