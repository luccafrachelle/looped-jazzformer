"""Run-directory resolution (P27): a ``halve_lr`` restart of runs/<name> lives in runs/<name>_lr2."""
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
