"""Train (or resume) one run: ``train.py configs/<name>.yaml [--runs runs]`` -> runs/<name>/.

Exit codes: 0 DONE, 3 DIVERGED/SPIKE, 4 DISKFULL (run_queue branches on them). Compiler caches live under
<root>/.cache/ (P2); the CUDA allocator config and CC are set by ``import jazzloop``.
"""
import argparse
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _var, _sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                   ("ZIG_GLOBAL_CACHE_DIR", "zig")):
    os.environ.setdefault(_var, str(_ROOT / ".cache" / _sub))

from jazzloop import ROOT  # noqa: E402  (after the cache variables)
from jazzloop.config import load_config  # noqa: E402
from jazzloop.train_loop import train  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    res = train(cfg, Path(a.runs) / cfg.name)
    print(f"{cfg.name}: {res['status']}" + (f" ({res['reason']})" if res.get("reason") else ""))
    code = res.get("exit_code")
    return 1 if code is None else int(code)


if __name__ == "__main__":
    sys.exit(main())
