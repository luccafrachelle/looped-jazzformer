"""Statistics for the preregistered hypotheses (PLAN §3, §8.2): group bootstrap, Δbpn, ρ against the text band,
difference in differences (H3), the elastic-depth check (H4), r*, decisions and robustness labels.

Every per-piece input is aligned by row (the same pieces in the same order); bpn is always a micro-average,
Σ bits / Σ notes, so each statistic is a function of column sums. The bootstrap resamples groups (albums in
PiJAMA, files in Aria, pianists in JTD) with all their pieces, or pieces when ``groups`` is None (secondary CI).
CIs are 95 % percentile intervals.
"""
from __future__ import annotations

from typing import Callable, Literal

import numpy as np
import pandas as pd

RHO_TEXT = (0.36, 0.53)          # preregistered ρ_text band (PLAN §3)
RHO_MIN_GAP_SE = 2.0             # ρ only if bpn_G8 − bpn_G20 > 2 SE (§8.2)
H4_RS = (1, 2, 3, 4, 5, 6, 8, 12)
H4_FLAT_RANGE = (6, 12)
H4_REL_TOL = 0.005               # upper CI bound of [bpn(r) − bpn(r_min)] / bpn(r_min) < 0.5 %
RSTAR_TOL, R_CAP = 0.002, 12     # r*: smallest r ≤ 12 within 0.2 % of the minimum (§8.1)
N_BOOT, BOOT_SEED, ALPHA = 10_000, 0, 0.05
RECUR_REL = 0.01                 # "ignores recurrence": bpn(r=1) − bpn(r=4) < 1 % of bpn(r=4) (§7.6)
HELDOUT_SUBSET_MAX = 0.08        # PRE robustness subset: Aria-test with heldout_score < 0.08 (§4.6, §8.2)
LABEL_TITLE = "al solapamiento de composiciones"
LABEL_ARIA = "a duplicados u obras compartidas"
LABEL_PRE_NOISE = "al ruido de PRE"
NO_RECUR = "el looped no usó la recurrencia"
NOT_INTERPRETABLE = "no interpretable"
LOOPED_ARMS = ("L4", "Lr")
BITS_COLS = ("bits_total", "bits_time", "bits_pitch", "bits_vel", "bits_dur", "bits_special")

Decision = Literal["A<B", "A>B", "no distinguible"]


# ---------------------------------------------------------------- bootstrap core


def _group_codes(groups, n: int) -> tuple[np.ndarray, int]:
    if groups is None:
        return np.arange(n), n
    g = np.asarray(groups)
    if len(g) != n:
        raise ValueError(f"{len(g)} groups for {n} pieces")
    _, codes = np.unique(g.astype(str), return_inverse=True)
    return codes, int(codes.max()) + 1 if n else 0


def _percentile_ci(reps: np.ndarray) -> tuple[float, float, float, int]:
    """(lo, hi, se, n_nonfinite): 95 % percentile CI and SD over the finite replicates, and how many were dropped
    (e.g. a ratio whose resampled denominator is 0)."""
    finite = np.isfinite(reps)
    ok, dropped = reps[finite], int((~finite).sum())
    if len(ok) == 0:
        return float("nan"), float("nan"), float("nan"), dropped
    lo, hi = np.percentile(ok, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi), float(ok.std(ddof=1)) if len(ok) > 1 else float("nan"), dropped


def group_bootstrap(stat_fn: Callable[[dict], np.ndarray], frames: dict[str, pd.DataFrame], groups,
                    n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Bootstrap of a statistic of column sums, resampling groups (with all their pieces) or, with
    ``groups=None``, pieces.

    ``frames`` maps names to per-piece frames aligned by row (numeric columns are summed). ``stat_fn`` receives
    ``{name: {col: sums}}`` where ``sums`` is a scalar for the point estimate and an array of shape (n_boot,)
    for the replicates, and must be vectorized over it. The same ``seed`` and groups give the same resamples,
    so separate calls on the same data are jointly consistent. Returns ``est, lo, hi, se`` (95 % percentile CI,
    SD of the finite replicates), ``n_boot``, ``n_nonfinite`` (replicates dropped as nan/inf), ``n_groups``,
    ``level`` ("group" | "piece")."""
    lens = {len(df) for df in frames.values()}
    if len(lens) != 1:
        raise ValueError(f"frames are not aligned: lengths {sorted(lens)}")
    n = lens.pop()
    codes, G = _group_codes(groups, n)
    names, cols, mats = [], [], []
    for name, df in frames.items():
        num = df.select_dtypes(include="number")
        for c in num.columns:
            names.append(name)
            cols.append(c)
        mats.append(num.to_numpy(dtype=np.float64))
    X = np.concatenate(mats, axis=1) if mats else np.zeros((n, 0))
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, X)                                   # per-group sums

    def unpack(v):
        out: dict = {name: {} for name in frames}
        for j, (name, c) in enumerate(zip(names, cols)):
            out[name][c] = v[..., j]
        return out

    est = float(np.asarray(stat_fn(unpack(S.sum(axis=0)))))
    rng = np.random.default_rng(seed)
    reps = np.empty(n_boot)
    chunk = max(1, min(n_boot, 4_000_000 // max(G, 1)))
    for s in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s)
        counts = rng.multinomial(G, np.full(G, 1.0 / G), size=k)  # G groups drawn with replacement
        with np.errstate(divide="ignore", invalid="ignore"):
            reps[s:s + k] = np.asarray(stat_fn(unpack(counts @ S)), dtype=np.float64)
    lo, hi, se, dropped = _percentile_ci(reps)
    return dict(est=est, lo=lo, hi=hi, se=se, n_boot=int(n_boot), n_nonfinite=dropped, n_groups=int(G),
                level="piece" if groups is None else "group")


def _frame(**cols) -> dict[str, pd.DataFrame]:
    return {"x": pd.DataFrame({k: np.asarray(v, dtype=np.float64) for k, v in cols.items()})}


def bpn_ci(bits, notes, groups, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """bpn = Σ bits / Σ notes with its bootstrap CI."""
    return group_bootstrap(lambda s: s["x"]["b"] / s["x"]["n"], _frame(b=bits, n=notes), groups, n_boot, seed)


def paired_delta(bits_a, bits_b, notes, groups, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Δbpn = Σ bits_a / Σ notes − Σ bits_b / Σ notes (same pieces), with ``bpn_a``, ``bpn_b`` and the CI."""
    out = group_bootstrap(lambda s: (s["x"]["a"] - s["x"]["b"]) / s["x"]["n"], _frame(a=bits_a, b=bits_b, n=notes),
                          groups, n_boot, seed)
    n = float(np.sum(notes))
    return {**out, "bpn_a": float(np.sum(bits_a)) / n, "bpn_b": float(np.sum(bits_b)) / n}


# ---------------------------------------------------------------- ρ (H2) and the difference in differences (H3)


def rho_vs_text(lo: float, hi: float, band: tuple[float, float] = RHO_TEXT) -> str:
    """Reading of ρ's CI against the text band: above, below, overlapping it, or undefined."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "indefinido"
    if lo > band[1]:
        return "mayor que en texto"
    if hi < band[0]:
        return "menor que en texto"
    return "como en texto"


def rho_bootstrap(bits_g8, bits_g20, bits_l4, notes, groups, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """ρ = (bpn_G8 − bpn_L4) / (bpn_G8 − bpn_G20) with its CI and ``vs_text``. If the gap bpn_G8 − bpn_G20 is
    ≤ 2 SE (bootstrap SE of the gap, same resamples), ρ, lo and hi are nan and ``vs_text`` is "indefinido"."""
    fr = _frame(g8=bits_g8, g20=bits_g20, l4=bits_l4, n=notes)
    gap = group_bootstrap(lambda s: (s["x"]["g8"] - s["x"]["g20"]) / s["x"]["n"], fr, groups, n_boot, seed)
    if gap["se"] > 0:
        gap_over_se = gap["est"] / gap["se"]
    else:  # degenerate resamples: any nonzero gap is "infinitely many" SE away
        gap_over_se = float("inf") if gap["est"] > 0 else float("-inf") if gap["est"] < 0 else float("nan")
    out = dict(gap=gap["est"], gap_se=gap["se"], gap_over_se=float(gap_over_se), n_boot=int(n_boot),
               n_groups=gap["n_groups"], level=gap["level"])
    if not gap_over_se > RHO_MIN_GAP_SE:
        return {**out, "rho": float("nan"), "lo": float("nan"), "hi": float("nan"), "se": float("nan"),
                "n_nonfinite": 0, "vs_text": "indefinido"}
    r = group_bootstrap(lambda s: (s["x"]["g8"] - s["x"]["l4"]) / (s["x"]["g8"] - s["x"]["g20"]), fr, groups,
                        n_boot, seed)
    return {**out, "rho": r["est"], "lo": r["lo"], "hi": r["hi"], "se": r["se"], "n_nonfinite": r["n_nonfinite"],
            "vs_text": rho_vs_text(r["lo"], r["hi"])}


def did_bootstrap(bits_l4_scr, bits_g20_scr, bits_l4_ft, bits_g20_ft, notes, groups, n_boot: int = N_BOOT,
                  seed: int = BOOT_SEED) -> dict:
    """Δ_SCR − Δ_FT with Δ = bpn(L4) − bpn(G20) on the same test pieces (bits already averaged across seeds)."""
    fr = _frame(ls=bits_l4_scr, gs=bits_g20_scr, lf=bits_l4_ft, gf=bits_g20_ft, n=notes)
    out = group_bootstrap(lambda s: ((s["x"]["ls"] - s["x"]["gs"]) - (s["x"]["lf"] - s["x"]["gf"])) / s["x"]["n"],
                          fr, groups, n_boot, seed)
    n = float(np.sum(notes))
    return {**out, "delta_scr": float(np.sum(bits_l4_scr) - np.sum(bits_g20_scr)) / n,
            "delta_ft": float(np.sum(bits_l4_ft) - np.sum(bits_g20_ft)) / n}


def did_signs(delta_scr_by_seed, delta_ft_by_seed) -> bool:
    """True iff Δ_SCR,s − Δ_FT,s′ < 0 for every (s, s′) pair (9 with 3 seeds each; PLAN §8.2, critique N6)."""
    return bool(all(s - f < 0 for s in delta_scr_by_seed for f in delta_ft_by_seed))


# ---------------------------------------------------------------- H4 and r*


def rstar(bpn_by_r: dict[int, float], tol: float = RSTAR_TOL, r_cap: int = R_CAP) -> int:
    """The smallest r ≤ ``r_cap`` with bpn ≤ (1 + tol)·min over r ≤ ``r_cap``."""
    cand = {int(r): float(b) for r, b in bpn_by_r.items() if int(r) <= r_cap}
    if not cand:
        raise ValueError(f"no r <= {r_cap} in {sorted(bpn_by_r)}")
    m = min(cand.values())
    return min(r for r, b in cand.items() if b <= (1 + tol) * m)


def h4_check(bits_by_r: dict[int, np.ndarray], notes, groups, rstar: int, recurrence_ok: bool = True,
             n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """H4 (PLAN §8.2) on per-piece bits already averaged across the 3 Lr-FT seeds.

    r_min = the r of lowest bpn in {1, 2, 3, 4, 5, 6, 8, 12} ∪ {r*}, restricted to r ≤ 12 (16 and 24 never
    enter). ``passes`` = (the CI of bpn(4) − bpn(1) lies below 0) and (for every evaluated r ∈ [6, 12], the upper
    CI bound of [bpn(r) − bpn(r_min)] / bpn(r_min) is < 0.005). ``table`` has every r given (descriptive beyond
    12). With ``recurrence_ok=False`` (P24): ``passes`` None and label "no interpretable"."""
    bits_by_r = {int(r): np.asarray(b, dtype=np.float64) for r, b in bits_by_r.items()}
    if not recurrence_ok:
        return dict(passes=None, label=NOT_INTERPRETABLE, reason=NO_RECUR, rstar=int(rstar))
    for r in (1, 4):
        if r not in bits_by_r:
            raise KeyError(f"h4_check needs r = {r}")
    n = float(np.sum(notes))
    bpn = {r: float(b.sum()) / n for r, b in bits_by_r.items()}
    cands = [r for r in sorted(set(H4_RS) | {int(rstar)}) if r <= R_CAP and r in bpn]
    r_min = min(cands, key=lambda r: (bpn[r], r))
    d41 = paired_delta(bits_by_r[4], bits_by_r[1], notes, groups, n_boot, seed)
    table = {}
    for r in sorted(bits_by_r):
        fr = _frame(a=bits_by_r[r], m=bits_by_r[r_min])
        rel = group_bootstrap(lambda s: (s["x"]["a"] - s["x"]["m"]) / s["x"]["m"], fr, groups, n_boot, seed)
        table[r] = dict(bpn=bpn[r], rel=rel["est"], rel_lo=rel["lo"], rel_hi=rel["hi"],
                        in_flat_range=bool(H4_FLAT_RANGE[0] <= r <= H4_FLAT_RANGE[1]))
    flat_rs = [r for r in table if table[r]["in_flat_range"]]
    if not flat_rs:
        raise KeyError(f"h4_check needs some r in {H4_FLAT_RANGE}")
    gain = bool(d41["hi"] < 0)
    flat = bool(all(table[r]["rel_hi"] < H4_REL_TOL for r in flat_rs))
    passes = gain and flat
    return dict(passes=passes, label="cumple" if passes else "no cumple", r_min=int(r_min), rstar=int(rstar),
                candidates=cands, delta_4_1=d41, gain_4_over_1=gain, flat_6_12=flat, table=table,
                tol=H4_REL_TOL, n_boot=int(n_boot))


# ---------------------------------------------------------------- per-seed frames


def seed_average(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Per-piece bits averaged across seeds. All frames must hold the same pieces (any row order) with the same
    ``n_notes``; the result is sorted by ``piece_id`` and keeps the first frame's other columns."""
    if not dfs:
        raise ValueError("no frames")
    sorted_ = [d.sort_values("piece_id").reset_index(drop=True) for d in dfs]
    ref = sorted_[0]
    for d in sorted_[1:]:
        if len(d) != len(ref) or not np.array_equal(d["piece_id"].to_numpy(), ref["piece_id"].to_numpy()):
            raise ValueError("seed frames hold different pieces")
        if not np.array_equal(d["n_notes"].to_numpy(), ref["n_notes"].to_numpy()):
            raise ValueError("seed frames disagree on n_notes")
    out = ref.copy()
    for c in BITS_COLS:
        if c in out.columns:
            out[c] = np.mean([d[c].to_numpy(dtype=np.float64) for d in sorted_], axis=0)
    return out


def memorization_gap(bits, notes, has_title_in_train: pd.Series, groups, n_boot: int = N_BOOT,
                     seed: int = BOOT_SEED) -> dict:
    """bpn(test pieces whose title is in train) − bpn(those whose title is not), with a bootstrap CI
    (descriptive: the two sets of tunes differ in more than that)."""
    has = np.asarray(has_title_in_train, dtype=bool)
    b, nn = np.asarray(bits, dtype=np.float64), np.asarray(notes, dtype=np.float64)
    fr = _frame(bt=b * has, nt=nn * has, bu=b * ~has, nu=nn * ~has)
    out = group_bootstrap(lambda s: s["x"]["bt"] / s["x"]["nt"] - s["x"]["bu"] / s["x"]["nu"], fr, groups, n_boot,
                          seed)
    return {**out, "bpn_with": float(b[has].sum() / nn[has].sum()), "bpn_without": float(b[~has].sum() / nn[~has].sum()),
            "n_with": int(has.sum()), "n_without": int((~has).sum())}


# ---------------------------------------------------------------- decisions and labels


def decide(boot: dict, per_seed_deltas: list[float] | None) -> Decision:
    """Δ = bpn(A) − bpn(B). "A<B" (or "A>B") only if the 95 % CI excludes 0 and, with seeds, every seed's Δ has
    that sign; otherwise "no distinguible"."""
    lo, hi = boot["lo"], boot["hi"]
    if np.isfinite(hi) and hi < 0:
        d, sgn = "A<B", -1
    elif np.isfinite(lo) and lo > 0:
        d, sgn = "A>B", 1
    else:
        return "no distinguible"
    if per_seed_deltas is not None and not all(np.sign(x) == sgn for x in per_seed_deltas):
        return "no distinguible"
    return d


def direction(delta: float) -> Decision:
    """Sign of a point Δ as a decision string (for the robustness subsets, where only the sign is compared)."""
    if np.isfinite(delta) and delta < 0:
        return "A<B"
    if np.isfinite(delta) and delta > 0:
        return "A>B"
    return "no distinguible"


def robust(decision_full: str, decision_subset: str, label: str) -> str:
    """A claim on the full set holds only if the robustness subset has the same sign (PLAN §8.2); else
    "no robusta " + label. A "no distinguible" full decision is returned unchanged."""
    if decision_full not in ("A<B", "A>B") or decision_subset == decision_full:
        return decision_full
    return f"no robusta {label}"


def pre_noise_flag(delta_g8_seeds: float, claimed_delta: float) -> bool:
    """True if |bpn(G8) − bpn(G8-s1)| after FT exceeds half the claimed |Δ| (the claim is not robust to PRE noise)."""
    return bool(abs(delta_g8_seeds) > abs(claimed_delta) / 2)


def interpretation_flags(recurrence_check: dict | None, recurrence_pre: dict) -> dict[str, dict]:
    """Per looped arm present in ``recurrence_pre`` (PLAN §7.6, §11): ``recurrence_ok`` is False when the sweep
    check says ``recurrence_ignored`` (or ``plan == "none"``: plan B also failed), which marks both L4 and Lr, or
    when ``recurrence_pre.json`` marks the arm (``ignored``). Then H1/H2 carry the caveat "el looped no usó la
    recurrencia" and H4/H5 are "no interpretable" for that arm. KeyError if an arm entry lacks ``ignored``."""
    rc = recurrence_check or {}
    sweep_ignored = bool(rc.get("recurrence_ignored", False)) or rc.get("plan") == "none"
    out = {}
    for arm in LOOPED_ARMS:
        if arm not in recurrence_pre:
            continue
        reasons = []
        if sweep_ignored:
            reasons.append("recurrence_check.json: recurrence_ignored (fin del barrido)")
        if bool(recurrence_pre[arm]["ignored"]):
            reasons.append("recurrence_pre.json: ignored (fin de PRE)")
        ok = not reasons
        out[arm] = dict(recurrence_ok=ok, h1_h2_caveat=None if ok else NO_RECUR,
                        h4_h5=None if ok else NOT_INTERPRETABLE, reasons=reasons)
    return out
