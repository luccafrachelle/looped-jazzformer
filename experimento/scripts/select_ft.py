"""Choose each arm's FT or SCR grid config (PLAN §7.4, §7.5): ``select_ft.py --regime ft|scr [--root .] [--results]``.

For every arm, among its grid runs runs/<regime>_<arm>_lr<f>_do<p> that are DONE (a DIVERGED or SPIKE run is
out of the selection), the run whose best branch has the lowest PiJAMA-val bpn (branches.csv; Lr at r = 4) wins.
Writes results/<regime>_choice.json (P25: ``{arm: {run, lr, dropout, branch_epoch, val_bpn, tokens_seen}}``,
tokens up to the chosen checkpoint) and points the symlink runs/<regime>_<arm>_s0 at the chosen run (the later
steps use that name, e.g. runs/ft_Lr_s0). Every link is checked before any is made, and the json is
written after the links. Idempotent. Exit 1 if a grid run is unfinished or an arm has no
finished run.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_configs as mc  # noqa: E402

from jazzloop import ROOT  # noqa: E402

FAILED = ("DIVERGED", "SPIKE")


class Incomplete(Exception):
    pass


def grid_runs(runs: Path, regime: str, arm: str) -> list[Path]:
    pat = re.compile(rf"^{regime}_{arm}_lr[0-9.e+-]+_do[0-9.]+$")
    return sorted(p for p in runs.iterdir() if pat.match(p.name) and p.is_dir() and not p.is_symlink())


def best_branch(run: Path) -> dict | None:
    p = run / "branches.csv"
    rows = [r for r in csv.DictReader(open(p))] if p.is_file() else []
    rows = [r for r in rows if r["val_bpn"] not in ("", None) and math.isfinite(float(r["val_bpn"]))]
    if not rows:
        return None
    best = min(rows, key=lambda r: float(r["val_bpn"]))  # first minimum = best.pt (saved on strict improvement)
    return {"branch_epoch": float(best["b_epoch"]), "val_bpn": float(best["val_bpn"]),
            "tokens_seen": int(float(best["tokens_seen"]))}


def choose(runs: Path, regime: str, arm: str) -> dict:
    cands = grid_runs(runs, regime, arm)
    if not cands:
        raise Incomplete(f"no {regime} grid runs for {arm} in {runs}")
    pending = [p.name for p in cands if not any((p / m).exists() for m in ("DONE", *FAILED))]
    if pending:
        raise Incomplete(f"unfinished grid runs: {', '.join(pending)}")
    scored = []
    for p in cands:
        if not (p / "DONE").exists():
            continue
        b = best_branch(p)
        if b is not None:
            scored.append((b["val_bpn"], p.name, p, b))
    if not scored:
        raise Incomplete(f"{regime} {arm}: no finished grid run with a branch")
    _, name, p, b = min(scored, key=lambda t: (t[0], t[1]))
    cfg = yaml.safe_load((p / "config.yaml").read_text())
    be = b["branch_epoch"]
    return {"run": name, "lr": float(cfg["lr"]), "dropout": float(cfg["model"]["dropout"]),
            "branch_epoch": int(be) if be == int(be) else be, "val_bpn": b["val_bpn"], "tokens_seen": b["tokens_seen"]}


def check_link(runs: Path, name: str, target: str) -> None:
    p = runs / name
    if (p.exists() or p.is_symlink()) and not p.is_symlink():
        raise Incomplete(f"{p} exists and is not a symlink")
    if not (runs / target).is_dir():
        raise Incomplete(f"link target {runs / target} is not a directory")


def link(runs: Path, name: str, target: str) -> None:
    p = runs / name
    tmp = runs / f".{name}.tmp"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    os.replace(tmp, p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regime", required=True, choices=["ft", "scr"])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--results", default=None, help="default: <root>/results")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    results, runs = (Path(a.results) if a.results else root / "results"), root / "runs"
    try:
        out = {arm: choose(runs, a.regime, arm) for arm in mc.ARMS}
        for arm, c in out.items():  # validate every link before touching any (no partial state)
            check_link(runs, f"{a.regime}_{arm}_s0", c["run"])
    except Incomplete as e:
        print(f"select_ft: {e}", file=sys.stderr)
        return 1
    for arm, c in out.items():
        link(runs, f"{a.regime}_{arm}_s0", c["run"])
    results.mkdir(parents=True, exist_ok=True)  # the json last: it exists only once every link points right
    (results / f"{a.regime}_choice.json").write_text(json.dumps(out, indent=2) + "\n")
    for arm, c in out.items():
        print(f"select_ft: {arm}: {c['run']} (branch epoch {c['branch_epoch']}, val bpn {c['val_bpn']:.4f}) "
              f"-> runs/{a.regime}_{arm}_s0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
