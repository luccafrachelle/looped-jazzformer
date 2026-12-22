"""Aggregate results per phase (PLAN §8.2, §6.4, §7.6).

usage: aggregate.py --phase pre|val|final [--data data/corpus] [--n-boot 10000] [--seed 0] [--no-accounting]

pre   reads the ``phase=final`` rows of val.csv (P20) of runs/pre_{G8,L4,G20,Lr,G8s1} (each resolved with
      ``resolve_run``, P27) and writes results/pre_summary.md (final Aria-val and zero-shot PiJAMA-val bpn per arm,
      L4 and Lr at r = 1 and 8, the looped monitors, the marks, and the gate G20 < G8 on Aria-val) and
      results/recurrence_pre.json (P25): ``{arm: {bpn_r1, bpn_r4, rel_gap, ignored}}`` for L4 and Lr, with
      rel_gap = (bpn(r=1) − bpn(r=4)) / bpn(r=4) on Aria-val and ignored = rel_gap < 1 % (PLAN §7.6).
val   writes results/rstar.json ``{rstar, bpn_by_r, tol, r_cap, run}`` from runs/ft_Lr_s0/eval/val_r*.json.
final reads the per-piece test evaluations (runs/<run>/eval/<split>[_r<r>].parquet, P21; looped arms at r = 4)
      and writes results/tables/*.csv, results/figures/*.png, results/h3.json (SCR-32), h3_scr16.json, h4.json and
      results/summary.md: bpn per arm and regime with its decomposition and CIs by group and by piece (PRE: the
      full Aria-test and the subset with heldout_score < 0.08; FT/SCR: PiJAMA-test, its title-disjoint rows and
      JTD), the H0/H1/L4−G20 contrasts with decisions and robustness labels, ρ against the text band, H3, H4 and
      the r curves, H5 (results/h5.json, forest plot), exit depth by type (results/exit_by_type.csv), the OA table
      (results/metrics/*_vs_real.csv), the PRE noise check, the memorization diagnostic and the §6.4 accounting.
      The recurrence interpretation flags (``stats.interpretation_flags``) are applied automatically.

results/ is ``jazzloop.guard.RESULTS_DIR``; runs/ and data/corpus are its siblings.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jazzloop import guard, stats
from jazzloop.runs import resolve_run

ARMS = ("G8", "L4", "G20", "Lr")
LOOPED = ("L4", "Lr")
MAIN_R = 4
LR_RS = (1, 2, 3, 4, 5, 6, 8, 12, 16, 24)
L4_RS = (2, 3, 4, 5, 6, 8)
SEEDS = (0, 1, 2)
CONTRASTS = (("G20-G8", "G20", "G8", "H0"), ("L4-G8", "L4", "G8", "H1"), ("L4-G20", "L4", "G20", "H2 (Δ)"))
CLAIMS = ("A<B", "A>B")
MISSING_SEEDS = "no distinguible (faltan semillas)"
# Seeds every arm must have for a claim (PLAN §8.2: the sign must agree in the 3 seeds). SCR G8/Lr have seed 0 only.
EXPECTED_SEEDS = {"pre": {a: (0,) for a in ARMS}, "ft": {a: SEEDS for a in ARMS},
                  "scr": {"G8": (0,), "L4": SEEDS, "G20": SEEDS, "Lr": (0,)},
                  "scr32": {"L4": SEEDS, "G20": SEEDS}}  # PLAN §7.5, amendment of 2026-12-22: L4 and G20 only
# Title-disjoint robustness applies to H1–H3 only (PLAN §8.2), not to H0; the PRE-noise override to any FT claim.
H1_H3 = ("L4-G8", "L4-G20")
TEST_SPLITS_READ = ("test", "aria_test", "jtd_eval")


class Missing(Exception):
    pass


def _fmt(x, nd=4) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    if isinstance(x, (float, np.floating)):
        return f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame, nd: int = 4) -> str:
    if df is None or len(df) == 0:
        return "_(sin datos)_\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(_fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(out) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- phase pre


def _final_val(run: Path) -> pd.DataFrame:
    f = run / "val.csv"
    if not f.is_file():
        raise Missing(f"{f} not found")
    v = pd.read_csv(f)
    v = v[v["phase"] == "final"]
    if v.empty:
        raise Missing(f"{f} has no phase=final rows (P20)")
    return v


def _val_bpn(v: pd.DataFrame, set_: str, r) -> float:
    sel = v[(v["set"] == set_) & (v["r"].isna() if r is None else v["r"] == r)]
    return float(sel["bpn"].iloc[-1]) if len(sel) else float("nan")


def phase_pre(runs: Path, results: Path) -> int:
    rows, rec = [], {}
    names = [f"pre_{a}" for a in ARMS] + ["pre_G8s1"]
    vals = {}
    for name in names:
        d = resolve_run(name, runs)
        v = _final_val(d)
        arm = name[4:]
        looped = arm in LOOPED
        r_main = MAIN_R if looped else None
        vals[arm] = v
        marks = [m for m in ("DONE", "ALERT", "ALERT_NORECUR", "DIVERGED", "SPIKE") if (d / m).exists()]
        mon = {}
        if looped and (d / "monitors.csv").is_file():
            m = pd.read_csv(d / "monitors.csv")
            if len(m):
                mon = m.iloc[-1][["state_norm", "token_cos", "wh_we_ratio"]].to_dict()
        rows.append({"Brazo": arm, "Corrida": d.name, "Aria-val": _val_bpn(v, "aria_val", r_main),
                     "PiJAMA-val (zero-shot)": _val_bpn(v, "pijama_val", r_main),
                     "Aria-val r=1": _val_bpn(v, "aria_val", 1) if looped else float("nan"),
                     "Aria-val r=8": _val_bpn(v, "aria_val", 8) if looped else float("nan"),
                     "‖h‖": mon.get("state_norm", float("nan")), "cos entre tokens": mon.get("token_cos", float("nan")),
                     "‖W_h‖/‖W_e‖": mon.get("wh_we_ratio", float("nan")), "Marcas": " ".join(marks) or "—"})
        if looped:
            b1, b4 = _val_bpn(v, "aria_val", 1), _val_bpn(v, "aria_val", MAIN_R)
            if not (np.isfinite(b1) and np.isfinite(b4)):
                raise Missing(f"{d}/val.csv lacks the final Aria-val bpn at r = 1 or 4")
            rel = (b1 - b4) / b4
            rec[arm] = {"bpn_r1": b1, "bpn_r4": b4, "rel_gap": rel, "ignored": bool(rel < stats.RECUR_REL)}
    t = pd.DataFrame(rows)
    g8, g20 = t.set_index("Brazo").loc["G8", "Aria-val"], t.set_index("Brazo").loc["G20", "Aria-val"]
    gate = bool(g20 < g8)
    md = ["# Resumen de PRE (Aria-val al final de PRE)\n", md_table(t),
          f"**Compuerta de H0 (G20 < G8 en Aria-val):** {'cumple' if gate else 'NO cumple'} "
          f"(G20 {_fmt(g20)} vs G8 {_fmt(g8)}). La afirmación se mide en Aria-test después del preregistro.\n",
          "## Criterio de recurrencia al final de PRE (PLAN §7.6)\n",
          "bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4) en Aria-val → el brazo ignora la recurrencia: H1/H2 con la salvedad "
          "\"el looped no usó la recurrencia\" y H4/H5 \"no interpretables\".\n",
          md_table(pd.DataFrame([{"Brazo": a, **v} for a, v in rec.items()]))]
    results.mkdir(parents=True, exist_ok=True)
    (results / "pre_summary.md").write_text("\n".join(md))
    _write_json(results / "recurrence_pre.json", rec)
    print(f"aggregate: gate G20 < G8 {'passes' if gate else 'FAILS'}; recurrence_pre "
          f"{ {a: v['ignored'] for a, v in rec.items()} } -> {results}")
    return 0


# ---------------------------------------------------------------- phase val


def phase_val(runs: Path, results: Path) -> int:
    d = resolve_run("ft_Lr_s0", runs)
    bpn = {}
    for f in sorted((d / "eval").glob("val_r*.json")):
        m = re.fullmatch(r"val_r(\d+)\.json", f.name)
        if m:
            bpn[int(m.group(1))] = float(json.loads(f.read_text())["bpn"])
    if not bpn:
        raise Missing(f"no {d}/eval/val_r*.json")
    r = stats.rstar(bpn, stats.RSTAR_TOL, stats.R_CAP)
    results.mkdir(parents=True, exist_ok=True)
    _write_json(results / "rstar.json", {"rstar": r, "bpn_by_r": {str(k): bpn[k] for k in sorted(bpn)},
                                         "tol": stats.RSTAR_TOL, "r_cap": stats.R_CAP, "run": d.name})
    print(f"aggregate: r* = {r} -> {results / 'rstar.json'}")
    return 0


# ---------------------------------------------------------------- phase final: loading


class Final:
    def __init__(self, runs: Path, results: Path, data: Path, n_boot: int, seed: int):
        self.runs, self.results, self.data, self.n_boot, self.seed = runs, results, data, n_boot, seed
        self.pj = self._meta(data / "pijama" / "tokens" / "pieces.parquet")
        self.aria = self._meta(data / "aria" / "pieces.parquet")
        self.flags = self._flags()
        self.missing: list[str] = []

    @staticmethod
    def _meta(p: Path) -> pd.DataFrame | None:
        return pd.read_parquet(p) if p.is_file() else None

    def _json(self, name: str):
        p = self.results / name
        return json.loads(p.read_text()) if p.is_file() else None

    def _flags(self) -> dict:
        pre = self._json("recurrence_pre.json")
        if pre is None:
            raise Missing("results/recurrence_pre.json not found (aggregate --phase pre)")
        return stats.interpretation_flags(self._json("recurrence_check.json"), pre)

    def rec_ok(self, arm: str) -> bool:
        """The arm's recurrence flag (KeyError if recurrence_pre.json has no entry for it)."""
        return bool(self.flags[arm]["recurrence_ok"])

    def load(self, name: str, split: str, r=None) -> pd.DataFrame | None:
        d = resolve_run(name, self.runs)
        stem = split if r is None else f"{split}_r{r}"
        p = d / "eval" / f"{stem}.parquet"
        if not p.is_file():
            self.missing.append(str(p.relative_to(self.runs.parent)))
            return None
        return pd.read_parquet(p).sort_values("piece_id").reset_index(drop=True)

    def seeds(self, regime: str, arm: str, split: str, r=None) -> dict[int, pd.DataFrame]:
        """Per-seed frames of an arm in a regime (pre: one model; arm "G8s1": the G8 seed-1 PRE lineage)."""
        if r is None and arm in LOOPED:
            r = MAIN_R
        if arm == "G8s1":
            names = {0: f"{regime}_G8s1"}
        elif regime == "pre":
            names = {0: f"pre_{arm}"}
        else:
            names = {s: f"{regime}_{arm}_s{s}" for s in SEEDS}
        out = {}
        for s, n in names.items():
            if not (resolve_run(n, self.runs)).exists():
                continue
            df = self.load(n, split, r)
            if df is not None:
                out[s] = df
        return out

    def mask(self, df: pd.DataFrame, subset: str) -> np.ndarray:
        pid = df["piece_id"].to_numpy()
        if subset == "aria_test_lt008":
            if self.aria is None:
                raise Missing("data/corpus/aria/pieces.parquet not found")
            return self.aria["heldout_score"].to_numpy(dtype=np.float64)[pid] < stats.HELDOUT_SUBSET_MAX
        if subset == "test_title_disjoint":
            if self.pj is None:
                raise Missing("data/corpus/pijama/tokens/pieces.parquet not found")
            return ~self.pj["has_title_in_train"].astype(bool).to_numpy()[pid]
        raise ValueError(subset)

    def has_title(self, df: pd.DataFrame) -> np.ndarray:
        return self.pj["has_title_in_train"].astype(bool).to_numpy()[df["piece_id"].to_numpy()]


def _bpn(df: pd.DataFrame, col: str = "bits_total") -> float:
    return float(df[col].sum() / df["n_notes"].sum())


def _sub(df: pd.DataFrame, m: np.ndarray) -> pd.DataFrame:
    return df[m].reset_index(drop=True)


REGIME_SPLITS = {"pre": ("aria_test", "aria_test_lt008"), "ft": ("test", "test_title_disjoint", "jtd_eval"),
                 "scr": ("test", "test_title_disjoint", "jtd_eval"),
                 "scr32": ("test", "test_title_disjoint", "jtd_eval")}
SUBSET_OF = {"aria_test_lt008": "aria_test", "test_title_disjoint": "test"}
MAIN_SPLIT = {"pre": "aria_test", "ft": "test", "scr": "test", "scr32": "test"}
ROBUST = {"pre": ("aria_test_lt008", stats.LABEL_ARIA), "ft": ("test_title_disjoint", stats.LABEL_TITLE),
          "scr": ("test_title_disjoint", stats.LABEL_TITLE),
          "scr32": ("test_title_disjoint", stats.LABEL_TITLE)}


def frames_for(F: Final, regime: str, arm: str, split: str) -> dict[int, pd.DataFrame]:
    base = SUBSET_OF.get(split, split)
    fr = F.seeds(regime, arm, base)
    if split != base:
        fr = {s: _sub(df, F.mask(df, split)) for s, df in fr.items()}
    return fr


# ---------------------------------------------------------------- phase final: sections


def bpn_table(F: Final) -> pd.DataFrame:
    rows = []
    for regime, splits in REGIME_SPLITS.items():
        for arm in (*ARMS, "G8s1"):
            for split in splits:
                fr = frames_for(F, regime, arm, split)
                if not fr:
                    continue
                for s, df in fr.items():
                    rows.append(dict(regime=regime, arm=arm, split=split, seed=str(s), bpn=_bpn(df),
                                     **{f"bpn_{k}": _bpn(df, f"bits_{k}") for k in ("time", "pitch", "vel", "dur")}))
                avg = stats.seed_average(list(fr.values()))
                nb, nn, g = avg["bits_total"], avg["n_notes"], avg["group"].to_numpy()
                cg = stats.bpn_ci(nb, nn, g, F.n_boot, F.seed)
                cp = stats.bpn_ci(nb, nn, None, F.n_boot, F.seed)
                rows.append(dict(regime=regime, arm=arm, split=split, seed="avg", bpn=_bpn(avg),
                                 **{f"bpn_{k}": _bpn(avg, f"bits_{k}") for k in ("time", "pitch", "vel", "dur")},
                                 lo=cg["lo"], hi=cg["hi"], lo_piece=cp["lo"], hi_piece=cp["hi"],
                                 n_pieces=len(avg), n_groups=cg["n_groups"], n_seeds=len(fr)))
    return pd.DataFrame(rows)


def _pair(fa: dict, fb: dict):
    a, b = stats.seed_average(list(fa.values())), stats.seed_average(list(fb.values()))
    if not np.array_equal(a["piece_id"].to_numpy(), b["piece_id"].to_numpy()):
        raise ValueError("contrast arms were evaluated on different pieces")
    return a, b


def g8_seed_gap(F: Final) -> float:
    """bpn(G8-s1 lineage) − bpn(G8 s0) after FT on PiJAMA-test (the PRE noise check)."""
    a, b = F.seeds("ft", "G8s1", "test"), F.seeds("ft", "G8", "test")
    if 0 not in a or 0 not in b:
        return float("nan")
    return _bpn(a[0]) - _bpn(b[0])


def missing_seeds(regime: str, arm: str, fr: dict) -> list[int]:
    return [s for s in EXPECTED_SEEDS[regime][arm] if s not in fr]


def contrasts_table(F: Final) -> pd.DataFrame:
    rows = []
    d_g8 = g8_seed_gap(F)
    for regime in ("pre", "ft", "scr", "scr32"):
        split = MAIN_SPLIT[regime]
        rsplit, rlabel = ROBUST[regime]
        for name, A, B, hyp in CONTRASTS:
            fa, fb = F.seeds(regime, A, split), F.seeds(regime, B, split)
            if not fa or not fb:
                continue
            a, b = _pair(fa, fb)
            notes, groups = a["n_notes"].to_numpy(), a["group"].to_numpy()
            boot = stats.paired_delta(a["bits_total"], b["bits_total"], notes, groups, F.n_boot, F.seed)
            piece = stats.paired_delta(a["bits_total"], b["bits_total"], notes, None, F.n_boot, F.seed)
            common = sorted(set(fa) & set(fb))
            per_seed = [_bpn(fa[s]) - _bpn(fb[s]) for s in common] if regime != "pre" else None
            lacking = {arm: m_ for arm in (A, B) if (m_ := missing_seeds(regime, arm, fa if arm == A else fb))}
            dec = MISSING_SEEDS if lacking else stats.decide(boot, per_seed)
            # PRE: the Aria subset is part of the criterion for H0 and H1; FT/SCR: title-disjoint for H1–H3 only
            robust_here = regime == "pre" or name in H1_H3
            m = F.mask(a, rsplit)
            sub_est = _bpn(_sub(a, m)) - _bpn(_sub(b, m)) if robust_here and m.any() else float("nan")
            final = stats.robust(dec, stats.direction(sub_est), rlabel) if robust_here else dec
            noise = bool(regime == "ft" and final in CLAIMS and np.isfinite(d_g8)
                         and stats.pre_noise_flag(d_g8, boot["est"]))
            if noise:
                final = f"no robusta {stats.LABEL_PRE_NOISE}"
            caveat = stats.NO_RECUR if "L4" in (A, B) and not F.rec_ok("L4") else ""
            rows.append(dict(regime=regime, split=split, contrast=name, hypothesis=hyp, est=boot["est"],
                             lo=boot["lo"], hi=boot["hi"], se=boot["se"], lo_piece=piece["lo"], hi_piece=piece["hi"],
                             n_groups=boot["n_groups"],
                             per_seed=json.dumps(None if per_seed is None else [round(x, 4) for x in per_seed]),
                             decision=dec, missing_seeds=json.dumps(lacking) if lacking else "",
                             subset=rsplit if robust_here else "", subset_est=sub_est, pre_noise=noise, final=final,
                             descriptive=regime in ("scr", "scr32"), caveat=caveat))
    return pd.DataFrame(rows)


def rho_table(F: Final) -> pd.DataFrame:
    rows = []
    for regime in ("pre", "ft", "scr"):
        fr = {a: F.seeds(regime, a, MAIN_SPLIT[regime]) for a in ("G8", "G20", "L4")}
        if not all(fr.values()):
            continue
        g8, g20 = _pair(fr["G8"], fr["G20"])
        l4, _ = _pair(fr["L4"], fr["G8"])
        notes, groups = g8["n_notes"].to_numpy(), g8["group"].to_numpy()
        r = stats.rho_bootstrap(g8["bits_total"], g20["bits_total"], l4["bits_total"], notes, groups, F.n_boot, F.seed)
        lacking = {a: m_ for a, f in fr.items() if (m_ := missing_seeds(regime, a, f))}
        rows.append(dict(regime=regime, split=MAIN_SPLIT[regime], rho=r["rho"], lo=r["lo"], hi=r["hi"],
                         gap=r["gap"], gap_over_se=r["gap_over_se"],
                         vs_text="no evaluado (faltan semillas)" if lacking else r["vs_text"],
                         missing_seeds=json.dumps(lacking) if lacking else "",
                         n_nonfinite=r["n_nonfinite"], n_boot=r["n_boot"],
                         descriptive=regime == "scr", caveat=stats.NO_RECUR if not F.rec_ok("L4") else ""))
    return pd.DataFrame(rows)


def h3(F: Final, scr: str = "scr32") -> dict | None:
    """H3 with the SCR runs of ``scr``: "scr32" decides, "scr" (16 epochs) is reported next to it (PLAN §7.5, §8.2)."""
    fr = {(reg, a): F.seeds(reg, a, "test") for reg in (scr, "ft") for a in ("L4", "G20")}
    if not all(fr.values()):
        return None
    ls, gs = _pair(fr[(scr, "L4")], fr[(scr, "G20")])
    lf, gf = _pair(fr[("ft", "L4")], fr[("ft", "G20")])
    if not np.array_equal(ls["piece_id"].to_numpy(), lf["piece_id"].to_numpy()):
        raise ValueError("SCR and FT were evaluated on different pieces")
    notes, groups = ls["n_notes"].to_numpy(), ls["group"].to_numpy()
    d = stats.did_bootstrap(ls["bits_total"], gs["bits_total"], lf["bits_total"], gf["bits_total"], notes, groups,
                            F.n_boot, F.seed)

    def per_seed(reg):
        a, b = fr[(reg, "L4")], fr[(reg, "G20")]
        return [_bpn(a[s]) - _bpn(b[s]) for s in sorted(set(a) & set(b))]
    ds, df_ = per_seed(scr), per_seed("ft")
    lacking = {f"{reg}_{arm}": m_ for (reg, arm), f in fr.items() if (m_ := missing_seeds(reg, arm, f))}
    m = F.mask(ls, "test_title_disjoint")
    sub = ((_bpn(_sub(ls, m)) - _bpn(_sub(gs, m))) - (_bpn(_sub(lf, m)) - _bpn(_sub(gf, m)))) if m.any() else np.nan
    if lacking:  # the 9 (s, s′) sign combinations need the 3 seeds of each arm
        signs, passes, label = None, None, "no evaluada (faltan semillas)"
    else:
        signs = stats.did_signs(ds, df_)
        passes = bool(d["hi"] < 0 and signs)
        label = "cumple" if passes else "no cumple"
        if passes:
            label = stats.robust("A<B", stats.direction(sub), stats.LABEL_TITLE).replace("A<B", "cumple")
    return dict(**d, delta_scr_by_seed=ds, delta_ft_by_seed=df_, signs_9=signs, passes=passes,
                missing_seeds=lacking, title_disjoint_est=sub, label=label,
                caveat=stats.NO_RECUR if not F.rec_ok("L4") else None)


def h4(F: Final) -> tuple[dict | None, pd.DataFrame]:
    rs_json = F._json("rstar.json")
    r_star = int(rs_json["rstar"]) if rs_json else None
    rs = sorted(set(LR_RS) | ({r_star} if r_star else set()))
    curves, by_r, lacking = [], {}, {}
    for r in rs:
        fr = F.seeds("ft", "Lr", "test", r)
        if m_ := missing_seeds("ft", "Lr", fr):
            lacking[str(r)] = m_
        if not fr:
            continue
        for s, df in fr.items():
            curves.append(dict(arm="Lr", seed=str(s), r=r, bpn=_bpn(df)))
        by_r[r] = stats.seed_average(list(fr.values()))
        curves.append(dict(arm="Lr", seed="avg", r=r, bpn=_bpn(by_r[r])))
    for r in L4_RS:
        df = F.load("ft_L4_s0", "test", r)
        if df is not None:
            curves.append(dict(arm="L4", seed="0", r=r, bpn=_bpn(df)))
    if r_star is None or not by_r:
        return None, pd.DataFrame(curves)
    if not F.rec_ok("Lr"):  # "no interpretable" regardless of the seeds present
        return stats.h4_check({}, [], [], r_star, recurrence_ok=False), pd.DataFrame(curves)
    if lacking:  # H4 averages the 3 seeds at every r: never mix seed and depth effects
        return dict(passes=None, label="no evaluada (faltan semillas)", reason=f"faltan semillas por r: {lacking}",
                    missing_seeds=lacking, rstar=r_star), pd.DataFrame(curves)
    ref = by_r[4]
    for r, df in by_r.items():
        if not np.array_equal(df["piece_id"].to_numpy(), ref["piece_id"].to_numpy()):
            raise ValueError(f"Lr r={r} was evaluated on different pieces")
    out = stats.h4_check({r: df["bits_total"].to_numpy() for r, df in by_r.items()}, ref["n_notes"].to_numpy(),
                         ref["group"].to_numpy(), r_star, n_boot=F.n_boot, seed=F.seed)
    return out, pd.DataFrame(curves)


def memorization(F: Final) -> pd.DataFrame:
    rows = []
    for regime in ("ft", "scr", "scr32"):
        for arm in ARMS:
            fr = F.seeds(regime, arm, "test")
            if not fr or F.pj is None:
                continue
            avg = stats.seed_average(list(fr.values()))
            has = F.has_title(avg)
            if has.all() or not has.any():
                continue
            m = stats.memorization_gap(avg["bits_total"], avg["n_notes"], has, avg["group"].to_numpy(), F.n_boot,
                                       F.seed)
            rows.append(dict(regime=regime, arm=arm, gap=m["est"], lo=m["lo"], hi=m["hi"],
                             n_nonfinite=m["n_nonfinite"], bpn_with=m["bpn_with"],
                             bpn_without=m["bpn_without"], n_with=m["n_with"], n_without=m["n_without"]))
    return pd.DataFrame(rows)


def pre_noise_table(F: Final, contrasts: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    d = g8_seed_gap(F)
    c = contrasts[contrasts["regime"] == "ft"] if len(contrasts) else contrasts  # any claimed FT Δ (PLAN §8.2)
    rows = [dict(contrast=r.contrast, claimed=r.est, half=abs(r.est) / 2, delta_g8_seeds=d,
                 flag=bool(np.isfinite(d) and stats.pre_noise_flag(d, r.est))) for r in c.itertuples()]
    return d, pd.DataFrame(rows)


def oa_table(F: Final) -> pd.DataFrame:
    rows = []
    for f in sorted((F.results / "metrics").glob("*_vs_real.csv")):
        df = pd.read_csv(f)
        df.insert(0, "system", f.name[:-len("_vs_real.csv")])
        rows.append(df)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def accounting(F: Final) -> pd.DataFrame:
    """PLAN §6.4 per arm and regime (seed 0): stored / non-embedding / adapter / effective parameters, training
    tokens and FLOPs, inference FLOPs per token at the evaluated r, tok/s, peak memory and estimated GPU hours."""
    import torch
    import yaml

    from jazzloop.flops import infer_flops_per_token, param_counts, train_flops_per_token
    from jazzloop.model import ModelConfig, build_model
    rs_json = F._json("rstar.json")
    rows = []
    for regime in ("pre", "ft", "scr", "scr32"):
        for arm in ARMS:
            name = f"pre_{arm}" if regime == "pre" else f"{regime}_{arm}_s0"
            d = resolve_run(name, F.runs)
            if not (d / "config.yaml").is_file():
                continue
            cfg = yaml.safe_load((d / "config.yaml").read_text())
            mc = ModelConfig(**cfg["model"])
            with torch.device("meta"):
                model = build_model(mc)
            pc = param_counts(model)
            core = sum(p.numel() for p in model.core.parameters()) if mc.arch == "looped" else 0
            log = pd.read_csv(d / "log.csv") if (d / "log.csv").is_file() else pd.DataFrame()
            tokens = float(log["tokens"].iloc[-1]) if len(log) else float("nan")
            tok_s = float(log["tok_s"].mean()) if len(log) else float("nan")
            for r in ([None] if mc.arch == "gpt" else
                      sorted({MAIN_R, int(rs_json["rstar"])}) if arm == "Lr" and rs_json else [MAIN_R]):
                rows.append(dict(regime=regime, arm=arm, run=d.name, r=r if r is not None else "",
                                 params_total=pc["total"], params_non_embedding=pc["non_embedding"],
                                 params_adapter=pc["adapter"],
                                 params_effective=pc["non_embedding"] + ((r or 1) - 1) * core,
                                 train_tokens=tokens, train_flops=train_flops_per_token(mc) * tokens,
                                 infer_flops_per_token=infer_flops_per_token(mc, r), tok_s=tok_s,
                                 peak_mem_gb=float(log["mem_gb"].max()) if len(log) else float("nan"),
                                 gpu_hours_est=tokens / tok_s / 3600 if tok_s and np.isfinite(tok_s) else float("nan")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_r_curves(curves: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    for (arm, seed), g in curves.groupby(["arm", "seed"]):
        g = g.sort_values("r")
        ax.plot(g["r"], g["bpn"], marker="o", lw=2.5 if seed == "avg" else 1, alpha=1 if seed == "avg" else 0.5,
                label=f"{arm} {'promedio' if seed == 'avg' else 's' + seed}")
    ax.axvline(12, color="grey", ls=":", lw=1)
    ax.set_xlabel("r (vueltas del núcleo)")
    ax.set_ylabel("bpn en PiJAMA-test")
    ax.set_xscale("log", base=2)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_h5_forest(h5: dict, path: Path) -> None:
    plt = _plt()
    from scipy import stats as sps
    fit = h5["fit"]
    G = int(fit.get("n_clusters", 2))
    t = float(sps.t.ppf(0.975, max(G - 1, 1)))
    rows = [("HCDF (s0)", fit["coef_hcdf"], fit.get("ci_lo_cr1"), fit.get("ci_hi_cr1"))]
    for s, v in sorted(h5.get("robustness", {}).items()):
        rows.append((f"HCDF (s{s})", v["coef_hcdf"], None, None))
    for n, c in fit.get("coefs", {}).items():
        se = fit.get("se_coefs", {}).get(n)
        rows.append((n, c, c - t * se if se is not None else None, c + t * se if se is not None else None))
    fig, ax = plt.subplots(figsize=(6, 0.4 * len(rows) + 1))
    for i, (n, c, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        if lo is not None and hi is not None:
            ax.plot([lo, hi], [y, y], color="C0")
        ax.plot([c], [y], "o", color="C1" if n.startswith("HCDF") else "C0")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=8)
    ax.axvline(0, color="grey", lw=1)
    ax.axvline(0.05, color="C3", ls="--", lw=1)
    ax.set_xlabel("coeficiente estandarizado de e_t (IC CR1, t(G−1))")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- phase final


def _dec_text(dec: str, A: str, B: str) -> str:
    return {"A<B": f"{A} < {B}", "A>B": f"{A} > {B}"}.get(dec, dec)


def phase_final(F: Final, do_accounting: bool) -> int:
    for split in TEST_SPLITS_READ:  # these results exist only after the preregistration
        guard.check_test_access(split)
    res = F.results
    (res / "tables").mkdir(parents=True, exist_ok=True)
    (res / "figures").mkdir(parents=True, exist_ok=True)
    bpn = bpn_table(F)
    con = contrasts_table(F)
    rho = rho_table(F)
    h3r, h3_16 = h3(F), h3(F, "scr")
    h4r, curves = h4(F)
    mem = memorization(F)
    d_g8, noise = pre_noise_table(F, con)
    oa = oa_table(F)
    acc = accounting(F) if do_accounting else pd.DataFrame()
    h5 = F._json("h5.json")
    for name, t in (("bpn", bpn), ("contrasts", con), ("rho", rho), ("r_curves", curves), ("memorization", mem),
                    ("pre_noise", noise), ("oa", oa), ("accounting", acc)):
        t.to_csv(res / "tables" / f"{name}.csv", index=False)
    if h3r is not None:
        _write_json(res / "h3.json", h3r)
    if h3_16 is not None:
        _write_json(res / "h3_scr16.json", h3_16)
    if h4r is not None:
        _write_json(res / "h4.json", h4r)
    if len(curves):
        fig_r_curves(curves, res / "figures" / "r_curves.png")
    if h5 is not None:
        fig_h5_forest(h5, res / "figures" / "h5_forest.png")

    def con_md(regime):
        c = con[con["regime"] == regime] if len(con) else con
        if not len(c):
            return md_table(None)
        names = {n: (A, B) for n, A, B, _ in CONTRASTS}
        t = pd.DataFrame({"Hipótesis": c["hypothesis"], "Δ": c["contrast"], "Δ bpn": c["est"],
                          "IC grupo": [f"[{_fmt(a)}; {_fmt(b)}]" for a, b in zip(c["lo"], c["hi"])],
                          "IC pieza": [f"[{_fmt(a)}; {_fmt(b)}]" for a, b in zip(c["lo_piece"], c["hi_piece"])],
                          "Por semilla": c["per_seed"], "Δ robustez": c["subset_est"],
                          "Lectura": [_dec_text(f, *names[n]) + (" (descriptivo)" if d else "")
                                      for f, n, d in zip(c["final"], c["contrast"], c["descriptive"])],
                          "Salvedad": c["caveat"]})
        return md_table(t)

    def bpn_md(regime):
        b = bpn[(bpn["regime"] == regime) & (bpn["seed"] == "avg")] if len(bpn) else bpn
        if not len(b):
            return md_table(None)
        b = b.assign(n_seeds=b["n_seeds"].astype(int).astype(str))
        return md_table(b[["arm", "split", "n_seeds", "bpn", "bpn_time", "bpn_pitch", "bpn_vel", "bpn_dur", "lo", "hi",
                           "lo_piece", "hi_piece"]])

    def rho_md(regime):
        r = rho[rho["regime"] == regime] if len(rho) else rho
        if not len(r):
            return "ρ: _(sin datos)_\n"
        r = r.iloc[0]
        return (f"ρ = {_fmt(r['rho'], 3)} [{_fmt(r['lo'], 3)}; {_fmt(r['hi'], 3)}] — {r['vs_text']} "
                f"(banda de texto {stats.RHO_TEXT[0]}–{stats.RHO_TEXT[1]}; brecha G8 − G20 = {_fmt(r['gap'])}, "
                f"{_fmt(r['gap_over_se'], 1)} SE; {r['n_nonfinite']} de {r['n_boot']} réplicas no finitas descartadas)"
                f"{' — descriptivo' if r['descriptive'] else ''}"
                f"{' — ' + r['caveat'] if r['caveat'] else ''}\n")

    md = ["# Resumen final\n",
          "IC 95 % por bootstrap por grupo (álbum en PiJAMA, archivo en Aria, pianista en JTD; "
          f"{F.n_boot} remuestreos, semilla {F.seed}) y por pieza (secundario). Δ = bpn(A) − bpn(B). "
          "Las lecturas aplican las reglas preregistradas (PLAN §8.2).\n",
          "## PRE (Aria-test)\n", bpn_md("pre"), con_md("pre"), rho_md("pre"),
          "## FT (PiJAMA-test, bits promediados entre semillas)\n", bpn_md("ft"), con_md("ft"), rho_md("ft"),
          "## SCR (PiJAMA-test)\n", bpn_md("scr"), con_md("scr"), rho_md("scr"),
          "## SCR-32 (PiJAMA-test; L4 y G20, enmienda de §7.5)\n", bpn_md("scr32"), con_md("scr32"),
          "## H3 (diferencia en diferencias)\n"]

    def h3_md(h3r, title):
        if h3r is None:
            return f"{title}: _(sin datos)_\n"
        signs = {True: "sí", False: "no", None: "—"}[h3r["signs_9"]]
        missing = f" Faltan semillas: {json.dumps(h3r['missing_seeds'])}." if h3r["missing_seeds"] else ""
        return (f"{title}: Δ_SCR − Δ_FT = {_fmt(h3r['est'])} [{_fmt(h3r['lo'])}; {_fmt(h3r['hi'])}] "
                  f"(Δ_SCR = {_fmt(h3r['delta_scr'])}, Δ_FT = {_fmt(h3r['delta_ft'])}); signo negativo en las "
                  f"9 combinaciones: {signs};{missing} título disjunto: "
                  f"{_fmt(h3r['title_disjoint_est'])}. **H3: {h3r['label']}**"
                  f"{' — ' + h3r['caveat'] if h3r['caveat'] else ''}\n")
    md += [h3_md(h3r, "Principal, SCR-32"), h3_md(h3_16, "Plan original, SCR a 16 épocas")]
    md.append("## H4 (profundidad elástica, Lr-FT)\n")
    if h4r is None:
        md.append("_(sin datos)_\n")
    elif h4r["passes"] is None:
        md.append(f"**H4: {h4r['label']}** ({h4r.get('reason')}).\n")
    else:
        t = pd.DataFrame([{"r": r, **v} for r, v in h4r["table"].items()])
        md += [f"r* = {h4r['rstar']}, r_mín = {h4r['r_min']}; bpn(4) − bpn(1) = {_fmt(h4r['delta_4_1']['est'])} "
               f"[{_fmt(h4r['delta_4_1']['lo'])}; {_fmt(h4r['delta_4_1']['hi'])}]. **H4: {h4r['label']}**\n",
               md_table(t), "![curvas de r](figures/r_curves.png)\n"]
    md.append("## H5 (profundidad de salida y HCDF)\n")
    if h5 is None:
        md.append("_(falta results/h5.json)_\n")
    else:
        fit = h5["fit"]
        md += [f"coef_hcdf = {_fmt(fit['coef_hcdf'])} [{_fmt(fit.get('ci_lo_cr1'))}; {_fmt(fit.get('ci_hi_cr1'))}], "
               f"p_wcb = {_fmt(fit.get('p_wcb'))}, p_perm = {_fmt(h5.get('placebo', {}).get('p_perm'))}. "
               f"**H5: {h5['decision']['label']}**\n", "![forest plot de H5](figures/h5_forest.png)\n"]
    md.append("## Profundidad de salida por tipo\n")
    p = res / "exit_by_type.csv"
    md.append(md_table(pd.read_csv(p), 3) if p.is_file() else "_(falta results/exit_by_type.csv)_\n")
    md += ["## Métricas de generación (OA contra lo real)\n", md_table(oa, 3)]
    md += ["## Chequeo del ruido de PRE (G8 vs G8-s1 después del FT)\n",
           f"|bpn(G8-s1) − bpn(G8)| = {_fmt(abs(d_g8) if np.isfinite(d_g8) else d_g8)}. Un Δ afirmado en FT se "
           "marca \"no robusto al ruido de PRE\" si esa diferencia supera la mitad de |Δ| (n = 2: chequeo de "
           "cordura).\n", md_table(noise)]
    md += ["## Diagnóstico de memorización (descriptivo)\n",
           "bpn(temas de test con título en train) − bpn(sin título en train), por brazo.\n", md_table(mem)]
    md += ["## Contabilidad (§6.4)\n", md_table(acc, 2) if do_accounting else "_(no calculada)_\n"]
    if F.missing:
        md += ["## Evaluaciones faltantes\n", "\n".join(f"- `{m}`" for m in sorted(set(F.missing))) + "\n"]
    (res / "summary.md").write_text("\n".join(md))
    print(f"aggregate: {res / 'summary.md'} ({len(set(F.missing))} missing evaluations)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["pre", "val", "final"])
    ap.add_argument("--data", default=None)
    ap.add_argument("--n-boot", type=int, default=stats.N_BOOT)
    ap.add_argument("--seed", type=int, default=stats.BOOT_SEED)
    ap.add_argument("--no-accounting", action="store_true")
    a = ap.parse_args(argv)
    results = Path(guard.RESULTS_DIR)
    runs = results.parent / "runs"
    try:
        if a.phase == "pre":
            return phase_pre(runs, results)
        if a.phase == "val":
            return phase_val(runs, results)
        data = Path(a.data) if a.data else results.parent / "data" / "corpus"
        return phase_final(Final(runs, results, data, a.n_boot, a.seed), not a.no_accounting)
    except Missing as e:
        print(f"aggregate: missing input: {e}", file=sys.stderr)
        return 1
    except PermissionError as e:
        print(f"aggregate: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
