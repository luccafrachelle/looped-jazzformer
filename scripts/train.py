"""Train (or resume) one run: ``train.py configs/<name>.yaml [--runs runs]`` -> runs/<name>/.

Exit codes: 0 DONE, 1 refused or crashed, 3 DIVERGED/SPIKE, 4 DISKFULL (run_queue branches on them). Compiler
caches live under <root>/.cache/ (P2); the CUDA allocator config and CC are set by ``import jazzloop``.

Every regime but smoke refuses to start (exit 1, nothing written) unless results/h5_mode.json has been committed
(PLAN §16, N10: the H5 label is fixed before any non-smoke run; prereg.py checks it again by commit ancestry) and
src/, scripts/ and tracked configs/ files have no uncommitted changes (``jazzloop.git_dirty``).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _var, _sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                   ("ZIG_GLOBAL_CACHE_DIR", "zig")):
    os.environ.setdefault(_var, str(_ROOT / ".cache" / _sub))

from jazzloop import ROOT, git_dirty  # noqa: E402  (after the cache variables)
from jazzloop.config import load_config  # noqa: E402
from jazzloop.train_loop import train  # noqa: E402

H5_MODE = "results/h5_mode.json"


class Refuse(Exception):
    pass


def start_check(regime: str, root: Path = ROOT) -> None:
    """Raise Refuse unless a ``regime`` run may start: smoke always; otherwise h5_mode.json committed, clean tree."""
    if regime == "smoke":
        return
    try:
        log = subprocess.run(["git", "log", "--format=%H", "--", H5_MODE], cwd=root, capture_output=True, text=True,
                             check=True).stdout
    except (subprocess.CalledProcessError, OSError) as e:
        raise Refuse(f"cannot read the git history of {root} ({e}); non-smoke runs need the git checkout") from None
    if not log.strip():
        raise Refuse(f"{H5_MODE} has never been committed: run scripts/set_h5_mode.py and commit it before any "
                     "non-smoke run (PLAN §16)")
    dirty = git_dirty(root)
    if dirty is None:
        raise Refuse(f"git status failed in {root}")
    if dirty:
        raise Refuse("uncommitted changes in src/, scripts/ or configs/ (commit them so env.git identifies the "
                     "code of this run):\n  " + "\n  ".join(dirty))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    try:
        start_check(cfg.regime)
    except Refuse as e:
        print(f"train: {cfg.name}: {e}", file=sys.stderr)
        return 1
    res = train(cfg, Path(a.runs) / cfg.name)
    print(f"{cfg.name}: {res['status']}" + (f" ({res['reason']})" if res.get("reason") else ""))
    code = res.get("exit_code")
    return 1 if code is None else int(code)


if __name__ == "__main__":
    sys.exit(main())
