"""Run-directory resolution (P27): a ``halve_lr`` restart of runs/<name> lives in runs/<name>_lr2."""
import math
from pathlib import Path

from . import ROOT

RUNS_DIR = ROOT / "runs"
FAILED_MARKS = ("DIVERGED", "SPIKE")


def resolve_run(name: str, runs_dir: Path = RUNS_DIR) -> Path:
    """runs/<name>_lr2 when runs/<name> is marked DIVERGED or SPIKE and <name>_lr2 has DONE; else runs/<name>."""
    runs_dir = Path(runs_dir)
    base, restart = runs_dir / name, runs_dir / f"{name}_lr2"
    if any((base / m).exists() for m in FAILED_MARKS) and (restart / "DONE").exists():
        return restart
    return base


def fmt_lr(lr: float) -> str:
    """Learning rate as it appears in run names: 4e-4, 1.6e-3, 2.5e-5 (mantissa with ``%g``, plain exponent)."""
    if not lr > 0:
        raise ValueError(f"lr must be > 0, got {lr}")
    e = math.floor(math.log10(lr))
    m = round(lr / 10 ** e, 6)
    if m >= 10:
        m, e = round(m / 10, 6), e + 1
    return f"{m:g}e{e}"
