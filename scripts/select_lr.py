"""Choose each arm's LR from the sweep (PLAN §7.2) and run the recurrence check (PLAN §7.6, §11).

usage: select_lr.py [--root .] [--results <root>/results]

Reads the final Aria-val bpn (val.csv rows with phase=final, P20; L4 and Lr at r = 4) of every configured sweep
run (configs/sweep_<arm>_lr*.yaml; L4 and Lr from configs/sweep_<arm>B_lr*.yaml once the plan-B sweep was
requested, P26). A run marked DIVERGED or SPIKE counts as bpn = inf.

1. Iterated edge rule: if an arm's best LR is the smallest or largest LR it tried and the arm has < 2 LRs
   outside its base grid, the next value in that direction (x2 or /2) goes to results/sweep_ext.json
   (``{"runs": [{"name", "arm", "lr", "planb"}]}``; then ``make_configs --phase sweep_ext``) -> exit 2.
   A diverged neighbour is never the best, so the rule stops by itself.
2. Recurrence check at the chosen LR, for L4 and Lr: triggered if bpn(r=1) - bpn(r=4) < 1 % of bpn(r=4).
   ‖W_h‖/‖W_e‖ (last row of monitors.csv) is recorded, never decides.
   - triggered, plan B not used yet: recurrence_check.json with plan "B", passes false -> exit 5
     (then ``make_configs --phase sweep_planb``, run the queue, run select_lr again);
   - triggered with plan B used: plan "none", recurrence_ignored true; L4 and Lr go back to the original
     configuration and its LRs -> exit 0 (H1/H2 carry the caveat, H4/H5 are not interpretable);
   - otherwise passes true, plan "original" or "B" -> exit 0.
   Exit 0 writes results/lr_choice.json and results/recurrence_check.json (P25 schemas).
Exit 1: a configured run is not finished, has no final row, or every LR of an arm diverged.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_configs as mc  # noqa: E402

from jazzloop import ROOT  # noqa: E402
from jazzloop.runs import fmt_lr  # noqa: E402

MAX_EXT = 2
RECUR_REL = 0.01
MAIN_R = 4
MARKS_FAILED = ("DIVERGED", "SPIKE")


class Incomplete(Exception):
    pass


def _final_bpn(run: Path, r: int | None) -> float:
    rows = [row for row in csv.DictReader(open(run / "val.csv"))
            if row["phase"] == "final" and row["set"] == "aria_val" and row["r"] == ("" if r is None else str(r))]
    if not rows:
        raise Incomplete(f"{run}: no final Aria-val row at r = {r} in val.csv")
    return float(rows[-1]["bpn"])


def _wh_ratio(run: Path) -> float | None:
    p = run / "monitors.csv"
    if not p.is_file():
        return None
    rows = [r for r in csv.DictReader(open(p)) if r["wh_we_ratio"] not in ("", None)]
    return float(rows[-1]["wh_we_ratio"]) if rows else None


def sweep_points(root: Path, arm: str, planb: bool) -> dict[float, float]:
    """{lr: final Aria-val bpn} of every configured sweep run of the arm (inf if it diverged)."""
    prefix = f"sweep_{arm}{'B' if planb else ''}_lr"
    out = {}
    for cfg in sorted((root / "configs").glob(f"{prefix}*.yaml")):
        lr = float(yaml.safe_load(cfg.read_text())["lr"])
        run = root / "runs" / cfg.stem
        if any((run / m).exists() for m in MARKS_FAILED):
            out[lr] = math.inf
        elif (run / "DONE").exists():
            out[lr] = _final_bpn(run, MAIN_R if arm in mc.LOOPED else None)
        else:
            raise Incomplete(f"{run} is not finished (no DONE, DIVERGED or SPIKE): run the queue first")
    if not out:
        raise Incomplete(f"no configs/{prefix}*.yaml")
    return out


def best_lr(points: dict[float, float]) -> float:
    finite = {lr: b for lr, b in points.items() if math.isfinite(b)}
    if not finite:
        raise Incomplete("every LR diverged")
    return min(finite, key=lambda lr: (finite[lr], lr))


def edge_rule(points: dict[float, float], grid) -> tuple[str, float]:
    """("pick", lr) or ("extend", next lr) for one arm (PLAN §7.2)."""
    best = best_lr(points)
    base = {fmt_lr(x) for x in grid}
    n_ext = sum(fmt_lr(lr) not in base for lr in points)
    if n_ext < MAX_EXT and best == min(points):
        return "extend", best / 2
    if n_ext < MAX_EXT and best == max(points):
        return "extend", best * 2
    return "pick", best


def recurrence(root: Path, arm: str, lr: float, planb: bool) -> dict:
    run = root / "runs" / mc.sweep_name(arm, lr, planb)
    b1, b4 = _final_bpn(run, 1), _final_bpn(run, MAIN_R)
    gap = (b1 - b4) / b4
    return {"lr": lr, "bpn_r1": b1, "bpn_r4": b4, "rel_gap": gap, "wh_we_ratio": _wh_ratio(run),
            "triggered": bool(gap < RECUR_REL)}


def _write(results: Path, name: str, obj) -> None:
    results.mkdir(parents=True, exist_ok=True)
    (results / name).write_text(json.dumps(obj, indent=2) + "\n")


def select(root: Path, results: Path) -> int:
    rc_path = results / "recurrence_check.json"
    prev = json.loads(rc_path.read_text()) if rc_path.is_file() else None
    planb_used = prev is not None and prev["plan"] in ("B", "none")
    planb = {a: planb_used and a in mc.LOOPED for a in mc.ARMS}

    choice, ext = {}, []
    for a in mc.ARMS:
        try:
            action, lr = edge_rule(sweep_points(root, a, planb[a]), mc.PLANB_GRID if planb[a] else mc.SWEEP_GRID[a])
        except Incomplete as e:
            raise Incomplete(f"{a}{' (plan B)' if planb[a] else ''}: {e}") from None
        if action == "extend":
            ext.append({"name": mc.sweep_name(a, lr, planb[a]), "arm": a, "lr": float(lr), "planb": planb[a]})
        choice[a] = lr
    if ext:
        _write(results, "sweep_ext.json", {"runs": ext})
        print("select_lr: best LR on the edge; extensions written to results/sweep_ext.json:")
        for e in ext:
            print(f"  {e['name']}")
        print("next: make_configs.py --phase sweep_ext, run_queue.py queues/sweep_ext.txt, select_lr.py")
        return 2

    arms = {a: recurrence(root, a, choice[a], planb[a]) for a in mc.LOOPED}
    triggered = any(v["triggered"] for v in arms.values())
    for a, v in arms.items():
        print(f"select_lr: {a} at lr {fmt_lr(v['lr'])}{' (plan B)' if planb[a] else ''}: bpn r=1 {v['bpn_r1']:.4f}, "
              f"r=4 {v['bpn_r4']:.4f}, gap {v['rel_gap']:.2%}{' -> ignores the recurrence' if v['triggered'] else ''}")
    if triggered and not planb_used:
        _write(results, "recurrence_check.json", {"plan": "B", "passes": False, "recurrence_ignored": False,
                                                  **mc.PLANB, "arms": arms})
        print("select_lr: recurrence check failed: plan B (PLAN §11). next: make_configs.py --phase sweep_planb, "
              "run_queue.py queues/sweep_planb.txt, select_lr.py")
        return 5
    if triggered:  # plan B failed too: back to the original configuration and its LRs
        for a in mc.LOOPED:
            choice[a] = best_lr(sweep_points(root, a, False))
        rc = {"plan": "none", "passes": False, "recurrence_ignored": True, **mc.ORIGINAL, "arms": arms}
        print("select_lr: plan B also ignores the recurrence: original configuration, recurrence_ignored "
              "(H1/H2 with the caveat, H4/H5 not interpretable)")
    else:
        rc = {"plan": "B" if planb_used else "original", "passes": True, "recurrence_ignored": False,
              **(mc.PLANB if planb_used else mc.ORIGINAL), "arms": arms}
    lc = {a: float(choice[a]) for a in ("G8", "G20", "L4", "Lr")} | {"plan": rc["plan"]}
    _write(results, "recurrence_check.json", rc)
    _write(results, "lr_choice.json", lc)
    print(f"select_lr: {', '.join(f'{a} {fmt_lr(choice[a])}' for a in mc.ARMS)} (plan {rc['plan']})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--results", default=None, help="default: <root>/results")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    try:
        return select(root, Path(a.results) if a.results else root / "results")
    except Incomplete as e:
        print(f"select_lr: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
