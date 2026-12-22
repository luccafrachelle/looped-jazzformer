"""Write the run configs of one phase: configs/<name>.yaml and the queue queues/<phase>.txt (PLAN §7, §10).

usage: make_configs.py --phase smoke|sweep|sweep_ext|sweep_planb|pre|ft|ft_seeds|scr|scr_seeds|scr32
                       [--root .] [--results <root>/results] [--overfit-piece ID]

Arms always in the order G8, L4, G20, Lr. Run names (= config stem = runs/<name>/):
  smoke        smoke_gpt512 (d 512, 8 heads, d_ff 1376, 8 layers; PiJAMA-train with augmentation, 150M tokens,
               LR 1e-3) and smoke_Lr_overfit (one piece, 300 steps, LR 5e-4, no augmentation, no dropout, no val)
  sweep        sweep_<arm>_lr<lr>: the 16 grid points of PLAN §7.2, 200M tokens
  sweep_ext    the extensions select_lr asked for in results/sweep_ext.json
  sweep_planb  sweep_<arm>B_lr<lr> (P26): L4 and Lr with the Huginn core (sandwich, random adapter), PLAN §11
  pre          pre_<arm> and pre_G8s1 (model_seed 1): D from results/phase0_bench.json, LR from lr_choice.json;
               refuses if P-all (in_pool n_tokens of data/corpus/aria/pieces.parquet) < 1.1 D (PLAN §10, Fase 1)
  ft           ft_<arm>_lr<f>_do<p>: f in {0.1, 0.3} x the PRE LR, dropout p in {0, 0.1}; init_from the PRE run
  ft_seeds     ft_<arm>_s1, _s2 (the config in ft_choice.json) and ft_G8s1 (G8's choice on pre_G8s1, seed 0)
  scr          scr_<arm>_lr<f>_do<p>: G20 and L4 with f in {1, 0.5}, p in {0.1, 0.3}; G8 and Lr with f 1, p 0.1
  scr_seeds    scr_L4_s1, _s2, scr_G20_s1, _s2 (the config in scr_choice.json)
  scr32        scr32_<arm>_s0, _s1, _s2 for L4 and G20: the config in scr_choice.json with a branch at epoch 32
               added (PLAN §7.5, amendment of 2026-12-22); trained from scratch, the 16-epoch runs stay

``on_diverge`` is halve_lr in pre, ft_seeds, scr_seeds and scr32 and drop elsewhere. After the sweep, L4 and Lr take
core_norm and adapter_init from results/recurrence_check.json (P25). The PRE run of an arm is resolved with
``resolve_run`` (P27): FT starts from its final.pt and FT/SCR scale the LR in its config.yaml. P17: GPT arms
get init_depth = n_layers and looped arms 20; GPT configs carry no looped-only model fields.
If results/phase0_bench.json has ``lr_fits_micro8`` false, every Lr config (any phase) gets micro_bs 4 x accum 16
(same 64 windows per step); the other configs keep base.yaml's 8 x 8.
Exit 0, or 1 with a message when an input is missing or not ready.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

from jazzloop import ROOT
from jazzloop.runs import fmt_lr, resolve_run

ARMS = ("G8", "L4", "G20", "Lr")
LOOPED = ("L4", "Lr")
SWEEP_GRID = {"G8": (4e-4, 8e-4, 1.6e-3, 3.2e-3), "G20": (2e-4, 4e-4, 8e-4, 1.6e-3),
              "L4": (1e-4, 2e-4, 4e-4, 8e-4), "Lr": (1e-4, 2e-4, 4e-4, 8e-4)}
PLANB_GRID = (2.5e-5, 5e-5, 1e-4, 2e-4)
ORIGINAL = {"core_norm": "pre", "adapter_init": "identity_e"}
PLANB = {"core_norm": "sandwich", "adapter_init": "random"}
BATCH_TOKENS = 64 * 2048
WARMUP = {"smoke": 150, "sweep": 150, "pre": 1000, "ft": 100, "scr": 200}  # P19
SMOKE_TOKENS, SWEEP_TOKENS = 150_000_000, 200_000_000
OVERFIT_STEPS = 300
FT_GRID = [(f, p) for f in (0.1, 0.3) for p in (0.0, 0.1)]
SCR_GRID = {"G8": [(1.0, 0.1)], "L4": [(f, p) for f in (1.0, 0.5) for p in (0.1, 0.3)],
            "G20": [(f, p) for f in (1.0, 0.5) for p in (0.1, 0.3)], "Lr": [(1.0, 0.1)]}
FT_EPOCHS, SCR_EPOCHS = [1, 2, 4], [2, 4, 8, 16]
SCR32_EPOCHS = [*SCR_EPOCHS, 32]
SCR_SUBSET_TOKENS = 2_000_000
SEEDS = (1, 2)
SCR_SEED_ARMS = ("L4", "G20")
POOL_MARGIN = 1.1  # PLAN §10, Fase 1: P-all >= D + held-out + 10 %
LR_MICRO4 = {"micro_bs": 4, "accum": 16}
PHASES = ("smoke", "sweep", "sweep_ext", "sweep_planb", "pre", "ft", "ft_seeds", "scr", "scr_seeds", "scr32")


class Refuse(Exception):
    pass


def arm_model(arm: str, inj: dict | None = None, dropout: float = 0.0) -> dict:
    """Model block of a run config (merged over configs/base.yaml)."""
    if arm in ("G8", "G20"):
        n = 8 if arm == "G8" else 20
        return {"arch": "gpt", "n_layers": n, "init_depth": n, "dropout": float(dropout)}
    if arm not in LOOPED:
        raise ValueError(f"unknown arm {arm!r}")
    m = {"arch": "looped", "prelude": 2, "core": 4, "coda": 2}
    m |= {"r_mode": "fixed", "r_fixed": 4} if arm == "L4" else {"r_mode": "pln", "r_mean": 4.0, "r_sigma": 0.5,
                                                                "r_cap": 12}
    return {**m, "bptt_max": 8, "init_depth": 20, **(inj or ORIGINAL), "dropout": float(dropout)}


def round_lr(x: float) -> float:
    """Derived LRs (factor x PRE LR, G8-s1's factor, halving) to 6 significant digits: no float noise in yaml."""
    return float(f"{float(x):.6g}")


def _g(x: float) -> str:
    return f"{x:g}"


def grid_name(regime: str, arm: str, f: float, p: float) -> str:
    return f"{regime}_{arm}_lr{_g(f)}_do{_g(p)}"


def sweep_name(arm: str, lr: float, planb: bool = False) -> str:
    return f"sweep_{arm}{'B' if planb else ''}_lr{fmt_lr(lr)}"


def sweep_cfg(arm: str, lr: float, planb: bool = False) -> dict:
    return {"name": sweep_name(arm, lr, planb), "regime": "sweep", "model": arm_model(arm, PLANB if planb else None),
            "lr": round_lr(lr), "warmup_steps": WARMUP["sweep"], "total_tokens": SWEEP_TOKENS, "train_set": "aria",
            "on_diverge": "drop"}


# ---------------------------------------------------------------- inputs

def _json(results: Path, name: str) -> dict:
    p = results / name
    if not p.is_file():
        raise Refuse(f"{p} does not exist")
    return json.loads(p.read_text())


def injection(results: Path) -> dict:
    """core_norm and adapter_init of L4 and Lr after the sweep (results/recurrence_check.json, P25)."""
    rc = _json(results, "recurrence_check.json")
    if rc["plan"] == "B" and not rc["passes"]:
        raise Refuse("recurrence_check.json asks for the plan-B sweep (plan B, passes false): run "
                     "--phase sweep_planb and select_lr first")
    return {"core_norm": rc["core_norm"], "adapter_init": rc["adapter_init"]}


def pool_tokens(root: Path) -> int:
    """P-all: tokens of the Aria pieces in the pretraining pool (in_pool) of data/corpus/aria/pieces.parquet."""
    import pandas as pd

    p = root / "data" / "corpus" / "aria" / "pieces.parquet"
    if not p.is_file():
        raise Refuse(f"{p} does not exist (build_aria.py)")
    df = pd.read_parquet(p, columns=["n_tokens", "in_pool"])
    return int(df.loc[df["in_pool"].astype(bool), "n_tokens"].sum())


def lr_fits_micro8(results: Path) -> bool:
    """phase0_bench.json's ``lr_fits_micro8``; True when the file or the key is absent (smoke may precede it)."""
    p = results / "phase0_bench.json"
    return json.loads(p.read_text()).get("lr_fits_micro8", True) is not False if p.is_file() else True


def pre_run(root: Path, tag: str) -> tuple[str, float]:
    """(init_from relative to root, LR) of the resolved PRE run pre_<tag> (P27); it must be DONE."""
    d = resolve_run(f"pre_{tag}", root / "runs")
    if not (d / "DONE").is_file() or not (d / "config.yaml").is_file():
        raise Refuse(f"{d} is not DONE (or has no config.yaml)")
    lr = float(yaml.safe_load((d / "config.yaml").read_text())["lr"])
    return (d / "final.pt").relative_to(root).as_posix(), lr


def _model_for(arm: str, inj: dict, dropout: float = 0.0) -> dict:
    return arm_model(arm, inj if arm in LOOPED else None, dropout)


# ---------------------------------------------------------------- phases

def phase_smoke(root: Path, results: Path, overfit_piece: int | None) -> list[dict]:
    if overfit_piece is None:
        overfit_piece = _first_train_piece(root)
    gpt = {"name": "smoke_gpt512", "regime": "smoke",
           "model": {"arch": "gpt", "d": 512, "n_heads": 8, "d_ff": 1376, "n_layers": 8, "init_depth": 8,
                     "dropout": 0.0},
           "lr": 1e-3, "warmup_steps": WARMUP["smoke"], "total_tokens": SMOKE_TOKENS, "train_set": "pijama",
           "augment": True, "on_diverge": "drop"}
    overfit = {"name": "smoke_Lr_overfit", "regime": "smoke", "model": arm_model("Lr"), "lr": 5e-4,
               "warmup_steps": WARMUP["smoke"], "total_tokens": OVERFIT_STEPS * BATCH_TOKENS, "train_set": "pijama",
               "piece_ids": [int(overfit_piece)], "augment": False, "val_sets": [], "on_diverge": "drop"}
    return [gpt, overfit]


def _first_train_piece(root: Path) -> int:
    from jazzloop.corpus import NoteStore

    d = root / "data" / "corpus" / "pijama" / "notes"
    if not d.exists():
        raise Refuse(f"{d} does not exist: pass --overfit-piece")
    return int(NoteStore(d).ids("train")[0])


def phase_sweep(root, results) -> list[dict]:
    return [sweep_cfg(a, lr) for a in ARMS for lr in SWEEP_GRID[a]]


def phase_sweep_ext(root, results) -> list[dict]:
    ext = _json(results, "sweep_ext.json")
    order = {a: i for i, a in enumerate(ARMS)}
    runs = sorted(ext["runs"], key=lambda r: order[r["arm"]])
    return [sweep_cfg(r["arm"], r["lr"], bool(r["planb"])) for r in runs]


def phase_sweep_planb(root, results) -> list[dict]:
    return [sweep_cfg(a, lr, planb=True) for a in LOOPED for lr in PLANB_GRID]


def phase_pre(root, results) -> list[dict]:
    D = _json(results, "phase0_bench.json").get("D")
    if D is None:
        raise Refuse("phase0_bench.json has D = null (no D fits in the budget): set D by hand")
    pool = pool_tokens(root)
    if D * POOL_MARGIN > pool:
        raise Refuse(f"D = {int(D):,} needs P-all >= {POOL_MARGIN} D = {int(D * POOL_MARGIN):,} tokens, but the "
                     f"in_pool Aria pieces have {pool:,} (PLAN §10, Fase 1): lower D in phase0_bench.json")
    lr, inj = _json(results, "lr_choice.json"), injection(results)

    def cfg(name, arm, model_seed):
        return {"name": name, "regime": "pre", "model": _model_for(arm, inj), "lr": round_lr(lr[arm]),
                "warmup_steps": WARMUP["pre"], "total_tokens": int(D), "train_set": "aria",
                "model_seed": model_seed, "final_dtype": "fp32", "keep_decay_start": True, "on_diverge": "halve_lr"}

    return [cfg(f"pre_{a}", a, 0) for a in ARMS] + [cfg("pre_G8s1", "G8", 1)]


def _ft(name, arm, inj, lr, dropout, init_from, seed, on_diverge) -> dict:
    return {"name": name, "regime": "ft", "model": _model_for(arm, inj, dropout), "lr": round_lr(lr),
            "warmup_steps": WARMUP["ft"], "branch_epochs": FT_EPOCHS, "train_set": "pijama", "augment": True,
            "seed": seed, "init_from": init_from, "on_diverge": on_diverge}


def _scr(name, arm, inj, lr, dropout, seed, on_diverge, epochs=SCR_EPOCHS) -> dict:
    return {"name": name, "regime": "scr", "model": _model_for(arm, inj, dropout), "lr": round_lr(lr),
            "warmup_steps": WARMUP["scr"], "branch_epochs": list(epochs), "train_set": "pijama", "augment": True,
            "train_subset_tokens": SCR_SUBSET_TOKENS, "seed": seed, "on_diverge": on_diverge}


def phase_ft(root, results) -> list[dict]:
    inj, out = injection(results), []
    for a in ARMS:
        init, lr = pre_run(root, a)
        out += [_ft(grid_name("ft", a, f, p), a, inj, f * lr, p, init, 0, "drop") for f, p in FT_GRID]
    return out


def phase_ft_seeds(root, results) -> list[dict]:
    inj, ch, out = injection(results), _json(results, "ft_choice.json"), []
    for a in ARMS:
        init, _ = pre_run(root, a)
        out += [_ft(f"ft_{a}_s{s}", a, inj, ch[a]["lr"], ch[a]["dropout"], init, s, "halve_lr") for s in SEEDS]
    _, g8_lr = pre_run(root, "G8")
    init, s1_lr = pre_run(root, "G8s1")
    factor = ch["G8"]["lr"] / g8_lr  # G8's chosen LR factor, applied to G8-s1's PRE LR
    out.append(_ft("ft_G8s1", "G8", inj, factor * s1_lr, ch["G8"]["dropout"], init, 0, "halve_lr"))
    return out


def phase_scr(root, results) -> list[dict]:
    inj, out = injection(results), []
    for a in ARMS:
        _, lr = pre_run(root, a)
        out += [_scr(grid_name("scr", a, f, p), a, inj, f * lr, p, 0, "drop") for f, p in SCR_GRID[a]]
    return out


def phase_scr_seeds(root, results) -> list[dict]:
    inj, ch = injection(results), _json(results, "scr_choice.json")
    return [_scr(f"scr_{a}_s{s}", a, inj, ch[a]["lr"], ch[a]["dropout"], s, "halve_lr")
            for a in SCR_SEED_ARMS for s in SEEDS]


def phase_scr32(root, results) -> list[dict]:
    inj, ch = injection(results), _json(results, "scr_choice.json")
    return [_scr(f"scr32_{a}_s{s}", a, inj, ch[a]["lr"], ch[a]["dropout"], s, "halve_lr", SCR32_EPOCHS)
            for a in SCR_SEED_ARMS for s in (0, *SEEDS)]


def build(phase: str, root: Path, results: Path, overfit_piece: int | None = None) -> list[dict]:
    cfgs = (phase_smoke(root, results, overfit_piece) if phase == "smoke"
            else globals()[f"phase_{phase}"](root, results))
    if not lr_fits_micro8(results):
        for c in cfgs:
            if c["model"].get("r_mode") == "pln":  # the Lr arm
                c.update(LR_MICRO4)
    return cfgs


def write(cfgs: list[dict], phase: str, root: Path) -> Path:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "queues").mkdir(parents=True, exist_ok=True)
    lines = []
    for c in cfgs:
        p = root / "configs" / f"{c['name']}.yaml"
        p.write_text(yaml.safe_dump(c, sort_keys=False))
        lines.append(p.relative_to(root).as_posix())
    q = root / "queues" / f"{phase}.txt"
    q.write_text("".join(f"{ln}\n" for ln in lines))
    return q


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", required=True, choices=PHASES)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--results", default=None, help="default: <root>/results")
    ap.add_argument("--overfit-piece", type=int, default=None,
                    help="smoke: PiJAMA-train piece for smoke_Lr_overfit (default: the first train piece)")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    results = Path(a.results) if a.results else root / "results"
    try:
        cfgs = build(a.phase, root, results, a.overfit_piece)
    except Refuse as e:
        print(f"make_configs: {e}", file=sys.stderr)
        return 1
    q = write(cfgs, a.phase, root)
    print(f"make_configs: {len(cfgs)} configs -> {q.relative_to(root)}")
    for c in cfgs:
        print(f"  {c['name']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
