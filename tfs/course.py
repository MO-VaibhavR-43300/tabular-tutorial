"""
Shared helpers for the exercises in exercises/: their tests and their notebooks' setup cells.
Lives in the installed `tfs` package so every part can `from tfs import course` with no sys.path edits.

Conventions
-----------
* Exact comparisons against `tfs` or the official TabPFN run in float64 on CPU
  (MPS has no float64; float32 would only tell us about rounding, not about logic).
* Every helper that needs the official `tabpfn` package degrades gracefully: `official_arch()`
  returns None if it cannot be imported, and tests print a skip message instead of failing.
"""

from __future__ import annotations

import functools
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from jaxtyping import Float
from torch import Tensor, nn

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from tfs.model import Config, TabPFNFromScratch

REPO_ROOT = Path(__file__).resolve().parents[1]
EXERCISES_DIR = REPO_ROOT / "exercises"
WEIGHTS_DIR = REPO_ROOT / "weights"
CLF_CKPT = WEIGHTS_DIR / "tabpfn-v2-classifier.ckpt"
REG_CKPT = WEIGHTS_DIR / "tabpfn-v2-regressor.ckpt"

# (n_columns, batch) cases from lesson 02: odd C (padding), single column, batches.
TABLE_CASES = [(7, 2), (4, 1), (1, 1), (20, 3)]


def ok(msg: str) -> None:
    """Print a test's success message."""
    print(f"✅ {msg}")


def skip(msg: str) -> None:
    """Print why a test was skipped."""
    print(f"⏭️  skipped: {msg}")


def assert_close(a: Tensor, b: Tensor, atol: float, what: str = "output") -> None:
    """allclose with an error message that says how wrong we are and where."""
    assert a.shape == b.shape, f"{what}: shape {tuple(a.shape)} != expected {tuple(b.shape)}"
    err = (a - b).abs()
    assert torch.allclose(a, b, atol=atol, rtol=0), (
        f"{what} does not match the reference: max |diff| = {err.max().item():.3e} "
        f"(tolerance {atol:.0e}), {int((err > atol).sum())} of {err.numel()} entries off"
    )


@functools.cache
def load_ckpt(path: Path = CLF_CKPT) -> dict[str, Any]:
    """Load a TabPFN checkpoint (cached): {'state_dict': tensors, 'config': hyperparameters, ...}."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run Part 0 first: its first cell downloads the released weights.")
    return torch.load(path, map_location="cpu", weights_only=False)


def config_from_ckpt(ck: dict[str, Any] | None = None) -> Config:
    """tfs.model.Config with the hyperparameters stored in the released classifier checkpoint."""
    from tfs.model import Config

    c = (ck or load_ckpt())["config"]
    return Config(
        emsize=c["emsize"],
        nlayers=c["nlayers"],
        nhead=c["nhead"],
        features_per_group=c["features_per_group"],
        n_out=c["max_num_classes"],
        is_classification=True,
    )


def set_seed(seed: int = 0) -> None:
    """Seed Python's, NumPy's and PyTorch's global random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return get_ipython() is not None


def save_fig(fig: Figure, name: str, dpi: int = 120) -> None:
    """Lay out `fig`, save it as figures/<name>.png next to the running part, then show it inline
    in Jupyter or close it in a plain script (where plt.show() would open a blocking window)."""
    import matplotlib.pyplot as plt

    out = Path("figures") / f"{name}.png"
    out.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    if _in_notebook():
        plt.show()
    else:
        plt.close(fig)


def released_model(kind: str = "classifier") -> tuple[TabPFNFromScratch, dict[str, Any]]:
    """The released TabPFN v2 weights loaded into the reference tfs.model.TabPFNFromScratch (eval mode, CPU, float32).
    Returns (model, checkpoint)."""
    from tfs.model import Config, TabPFNFromScratch

    if kind == "classifier":
        ck = load_ckpt(CLF_CKPT)
        cfg = config_from_ckpt(ck)
    elif kind == "regressor":
        ck = load_ckpt(REG_CKPT)
        cfg = Config(n_out=ck["state_dict"]["criterion.borders"].numel() - 1, is_classification=False)
    else:
        raise ValueError(f"kind must be 'classifier' or 'regressor', got {kind!r}")
    return TabPFNFromScratch(cfg).load_official_checkpoint(ck["state_dict"]).eval(), ck


@functools.cache
def official_arch() -> nn.Module | None:
    """Prior Labs' TabPFNV2 module with the released classifier weights (eval mode, float32), or None."""
    try:
        from tabpfn.architectures import tabpfn_v2 as official_mod
    except Exception:
        return None
    ck = load_ckpt()
    cfg, _ = official_mod.parse_config(ck["config"])
    net = official_mod.get_architecture(cfg)
    net.load_state_dict(ck["state_dict"])
    return net.eval()


def randomise_(module: nn.Module, seed: int = 0, std: float = 0.15) -> nn.Module:
    """Overwrite every parameter with N(0, std^2) noise.

    Freshly initialised TabPFN blocks have zero output projections (each block is the identity
    plus LayerNorm), so a test on default weights would not exercise attention or the MLP at all.
    """
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64).to(p.dtype) * std)
    return module


def make_test_table(
    R: int = 120, N: int = 80, C: int = 7, B: int = 2, n_classes: int = 3, seed: int = 0
) -> tuple[Float[Tensor, "R B C"], Float[Tensor, "N B"]]:
    """A deliberately awkward table: a constant column, ~5% NaN, one +inf, one -inf, integer-ish labels.

    Returns x (R, B, C) float64 and y (N, B) float64 with labels in 0..n_classes-1.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, B, C, generator=g, dtype=torch.float64)
    x[:, :, min(3, C - 1)] = 1.0  # constant column -> must be dropped
    x[torch.rand(R, B, C, generator=g) < 0.05] = float("nan")
    x[5, 0, 0] = float("inf")
    x[6, -1, -1] = float("-inf")
    w = torch.randn(C, generator=g, dtype=torch.float64)
    z = torch.nan_to_num(x[:N], posinf=0.0, neginf=0.0) @ w  # (N, B)
    cuts = torch.quantile(z.flatten(), torch.linspace(0, 1, n_classes + 1, dtype=torch.float64)[1:-1])
    y = torch.bucketize(z, cuts).to(torch.float64)
    return x, y


def load_from_part(part_dir: str | Path, name: str, use_solutions: bool = False) -> Any:
    """Run `part_dir`'s exercises.py (YOUR code) or solutions.py (reference code) and return the object `name` from it.

    Used by the USE_MY_MODEL / USE_MY_PRIOR switches in Part 3. Costs a few seconds (the whole part
    file runs, tests included, with its output hidden). Restores global state the part file changes
    (cwd, sys.path, the `tests` module cache, torch autograd mode).
    """
    import contextlib
    import io
    import os
    import runpy
    import sys

    part = Path(part_dir)
    if not part.is_absolute():
        part = (EXERCISES_DIR / part).resolve()
    script = part / ("solutions.py" if use_solutions else "exercises.py")
    saved = dict(
        cwd=os.getcwd(), path=list(sys.path), tests=sys.modules.pop("tests", None), grad=torch.is_grad_enabled()
    )
    buf = io.StringIO()
    try:
        os.chdir(part)
        sys.path.insert(0, str(part))
        with contextlib.redirect_stdout(buf):
            ns = runpy.run_path(str(script), run_name="__loaded_part__")
    except (NotImplementedError, AssertionError) as e:
        kind = "has an unimplemented exercise" if isinstance(e, NotImplementedError) else "has a failing test"
        raise RuntimeError(
            f"❌ {script.relative_to(REPO_ROOT)} {kind}: {type(e).__name__}: {e}\n"
            f"   Finish {part.name} first (every test cell there must pass), or set the USE_MY_* switch to False "
            "to use the reference implementation in tfs/."
        ) from None
    finally:
        os.chdir(saved["cwd"])
        sys.path[:] = saved["path"]
        sys.modules.pop("tests", None)
        if saved["tests"] is not None:
            sys.modules["tests"] = saved["tests"]
        torch.set_grad_enabled(saved["grad"])
    print(f"loaded `{name}` from {script.relative_to(REPO_ROOT)}")
    return ns[name]
