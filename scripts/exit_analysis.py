"""Exit-depth analysis of Lr-FT (H5, PLAN §8.3).

usage: exit_analysis.py --run runs/ft_Lr_s0 --split val --calibrate
       exit_analysis.py --run runs/ft_Lr_s0 --split test --seeds 0,1,2
         [--ckpt best|final] [--data data/corpus] [--tokenizer data/tokenizer/tsd10ms.json]
         [--g20-tokens runs/ft_G20_s0/eval/test_tokens.parquet] [--r-max 16] [--micro-bs 4]
         [--seq-len 2048] [--stride 1024] [--n-wcb 9999] [--n-placebo 99]

--calibrate (val): τ* with mean exit depth 4 on PiJAMA-val -> results/tau.json (P25):
  {"tau_star", "target_mean", "mean_depth", "by_type": {type: mean e at τ*},
   "huginn": {"5e-4": {"mean_depth", "by_type"}, "1e-3": {...}}, "convergence": {"mean_depth", "by_type"}, ...}.
test (after the preregistration): per seed s, the run named like --run with its "_s<k>" suffix replaced by
"_s<s>"; τ* from results/tau.json; covariates joined to G20-FT seed 0's per-token bits (P21: no r suffix).
The decision uses seed 0 (which --seeds must include); the others are robustness (sign, threshold, p values).
Writes results/h5.json (fit, placebo, decision, matched gap, secondaries, robustness) and
results/exit_by_type.csv (seed, type, n, mean e at τ*, at the Huginn τs, mean c_t).

The decision reads results/h5_mode.json (mode; its ``hcdf_validation_sha256`` must match the
results/hcdf_validation.json read, else exit 1), results/hcdf_validation.json (passes) and the recurrence flags
(``recurrence_ok``): results/recurrence_pre.json is required (Lr ``ignored``); results/recurrence_check.json, if
present, also counts (``recurrence_ignored`` or ``plan == "none"``). h5.json carries ``analysis_choices``
(``H5_ANALYSIS_CHOICES``) and ``coverage`` (kept / Pitch rows of the seed-0 fit).

The split's ids come from the store (and its test guard) before any model is loaded or anything written.
Never passes model_free=True. results/ is ``jazzloop.guard.RESULTS_DIR``.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from jazzloop import guard
from jazzloop.corpus import NoteStore, TokenStore
from jazzloop.exit_analysis import (H5_ANALYSIS_CHOICES, HUGINN_TAUS, TYPE_NAMES, calibrate_tau, convergence_depth, covariates,
                                    exit_depth, fit_h5, h5_decision, iterate_stats, matched_gap, placebo_h5,
                                    secondary_h5)
from jazzloop.model import load_checkpoint
from jazzloop.tokenizer import Tok, build_tokenizer, load_tok

TARGET_MEAN = 4.0
MAIN_SEED = 0  # PLAN §8.3: the H5 decision uses Lr-FT seed 0; other seeds are robustness


def _ckpt(run: Path, which: str | None) -> Path:
    if which:
        return run / f"{which}.pt"
    return next((p for p in (run / "best.pt", run / "final.pt") if p.exists()), run / "best.pt")


def _seed_run(run: Path, seed: int) -> Path:
    """runs/ft_Lr_s0 -> runs/ft_Lr_s<seed> (a name without a seed suffix gets one)."""
    if re.search(r"_s\d+$", run.name):
        return run.with_name(re.sub(r"_s\d+$", f"_s{seed}", run.name))
    return run.with_name(f"{run.name}_s{seed}")


def _depth_summary(stats: dict, tok: Tok, tau_star: float) -> dict:
    types = np.array([TYPE_NAMES[int(x)] for x in tok.type_of[stats["target"]]])

    def summ(d):
        return {"mean_depth": float(d.mean()),
                "by_type": {t: float(d[types == t].mean()) for t in sorted(set(types.tolist()))}}
    e = exit_depth(stats["kl"], tau_star)
    out = {"tau_star": float(tau_star), **summ(e)}
    out["huginn"] = {k: summ(exit_depth(stats["kl"], v)) for k, v in HUGINN_TAUS.items()}
    out["convergence"] = summ(convergence_depth(stats["kl_final"], tau_star))
    return out


def _by_type_rows(stats: dict, tok: Tok, tau_star: float, seed: int) -> pd.DataFrame:
    types = [TYPE_NAMES[int(x)] for x in tok.type_of[stats["target"]]]
    d = pd.DataFrame({"type": types, "e_tau_star": exit_depth(stats["kl"], tau_star),
                      **{f"e_tau_{k}": exit_depth(stats["kl"], v) for k, v in HUGINN_TAUS.items()},
                      "c_tau_star": convergence_depth(stats["kl_final"], tau_star)})
    g = d.groupby("type")
    out = g.mean().reset_index()
    out.insert(1, "n", g.size().to_numpy())
    out.insert(0, "seed", seed)
    return out


def recurrence_ok(results: Path) -> bool:
    """False if Lr ignores recurrence (PLAN §7.6). results/recurrence_pre.json is required and authoritative
    (``{"Lr": {"ignored": bool, ...}}``; FileNotFoundError / KeyError if it or the Lr entry is missing); if
    results/recurrence_check.json exists (P25), ``recurrence_ignored`` true or ``plan == "none"`` also make it False.
    Task 16 replaces this with ``stats.interpretation_flags``."""
    pre = json.loads((results / "recurrence_pre.json").read_text())
    if "Lr" not in pre or "ignored" not in pre["Lr"]:
        raise KeyError("recurrence_pre.json has no Lr.ignored entry")
    ok = not bool(pre["Lr"]["ignored"])
    check = results / "recurrence_check.json"
    if check.exists():
        c = json.loads(check.read_text())
        ok = ok and not bool(c.get("recurrence_ignored", False)) and c.get("plan") != "none"
    return bool(ok)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--ckpt", choices=["best", "final"], default=None)
    ap.add_argument("--data", default="data/corpus")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--g20-tokens", default="runs/ft_G20_s0/eval/test_tokens.parquet")
    ap.add_argument("--r-max", type=int, default=16)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=1024)
    ap.add_argument("--n-wcb", type=int, default=9999)
    ap.add_argument("--n-placebo", type=int, default=99)
    a = ap.parse_args(argv)
    if a.calibrate != (a.split == "val"):
        print("exit_analysis: --calibrate goes with --split val, the H5 analysis with --split test", file=sys.stderr)
        return 2
    data, run, results = Path(a.data), Path(a.run), Path(guard.RESULTS_DIR)
    store = TokenStore(data / "pijama" / "tokens")
    try:
        ids = store.ids(a.split)  # the guard runs before anything is loaded or written
    except PermissionError as e:
        print(f"exit_analysis: {e}", file=sys.stderr)
        return 1
    tok = load_tok(a.tokenizer) if Path(a.tokenizer).exists() else Tok(build_tokenizer())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(r_max=a.r_max, seq_len=a.seq_len, stride=a.stride, micro_bs=a.micro_bs, pad=tok.pad)

    if a.calibrate:
        model = load_checkpoint(_ckpt(run, a.ckpt), device)
        st = iterate_stats(model, store, ids, **kw)
        tau = calibrate_tau(st["kl"], TARGET_MEAN)
        out = {**_depth_summary(st, tok, tau), "target_mean": TARGET_MEAN, "run": str(run), "split": "val",
               "r_max": a.r_max, "n_tokens": int(len(st["target"]))}
        results.mkdir(parents=True, exist_ok=True)
        (results / "tau.json").write_text(json.dumps(_jsonable(out), indent=2) + "\n")
        print(f"exit_analysis: tau* = {tau:.3g} (mean depth {out['mean_depth']:.3f}) -> {results / 'tau.json'}")
        return 0

    try:
        tau = float(json.loads((results / "tau.json").read_text())["tau_star"])
        h5_mode = json.loads((results / "h5_mode.json").read_text())
        mode = h5_mode["mode"]
        val_bytes = (results / "hcdf_validation.json").read_bytes()
        if h5_mode["hcdf_validation_sha256"] != hashlib.sha256(val_bytes).hexdigest():
            print("exit_analysis: results/hcdf_validation.json does not match the sha256 recorded in "
                  "results/h5_mode.json", file=sys.stderr)
            return 1
        hcdf_valid = bool(json.loads(val_bytes)["passes"])
        rec_ok = recurrence_ok(results)
        g20 = pd.read_parquet(a.g20_tokens)
    except (FileNotFoundError, KeyError) as e:
        print(f"exit_analysis: missing input: {e}", file=sys.stderr)
        return 1
    notes = NoteStore(data / "pijama" / "notes")
    seeds = [int(s) for s in a.seeds.split(",")]
    if MAIN_SEED not in seeds:
        print(f"exit_analysis: --seeds must include {MAIN_SEED} (the H5 decision uses seed {MAIN_SEED})",
              file=sys.stderr)
        return 2
    per_seed, by_type = {}, []
    for s in seeds:
        r = _seed_run(run, s)
        model = load_checkpoint(_ckpt(r, a.ckpt), device)
        st = iterate_stats(model, store, ids, **kw)
        del model
        by_type.append(_by_type_rows(st, tok, tau, s))
        df = covariates(st, store, notes, tok, g20, tau=tau)
        fit = fit_h5(df, n_wcb=a.n_wcb, seed=0)
        pl = placebo_h5(df, notes, n=a.n_placebo, seed=0)
        per_seed[s] = dict(run=str(r), fit=fit, placebo=pl, depth=_depth_summary(st, tok, tau),
                           decision=h5_decision(fit, pl, hcdf_valid, rec_ok, mode),
                           matched_gap=matched_gap(df), secondary=secondary_h5(df))
        print(f"exit_analysis: seed {s}: coef_hcdf {fit['coef_hcdf']:.4f} p_wcb {fit['p_wcb']:.4f} "
              f"p_perm {pl['p_perm']:.3f}")
    main_s = MAIN_SEED
    m = per_seed[main_s]
    ref_sign = np.sign(m["fit"]["coef_hcdf"])
    robust = {str(s): dict(run=v["run"], coef_hcdf=v["fit"]["coef_hcdf"], p_wcb=v["fit"]["p_wcb"],
                           p_perm=v["placebo"]["p_perm"], same_sign=bool(np.sign(v["fit"]["coef_hcdf"]) == ref_sign),
                           passes=v["decision"]["passes"], failing=v["decision"]["failing"])
              for s, v in per_seed.items() if s != main_s}
    out = dict(seed=main_s, tau_star=tau, mode=mode, hcdf_valid=hcdf_valid, recurrence_ok=rec_ok,
               g20_tokens=str(a.g20_tokens), coverage=m["fit"]["coverage"],
               analysis_choices=H5_ANALYSIS_CHOICES, **m, robustness=robust)
    results.mkdir(parents=True, exist_ok=True)
    (results / "h5.json").write_text(json.dumps(_jsonable(out), indent=2) + "\n")
    pd.concat(by_type, ignore_index=True).to_csv(results / "exit_by_type.csv", index=False)
    print(f"exit_analysis: H5 {out['decision']['label']} -> {results / 'h5.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
