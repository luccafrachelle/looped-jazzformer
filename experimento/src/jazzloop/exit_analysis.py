"""Exit-depth analysis of the looped model (H5, PLAN §8.3).

- ``iterate_stats``: teacher-forced pass up to r_max iterations, reading the logits at every iteration
  (``LoopedLM.forward(readout="all")``); per scored target: KL(p_i ‖ p_{i−1}), KL(p_{r_max} ‖ p_i), NLL_i and H_i.
- ``exit_depth`` / ``convergence_depth`` / ``calibrate_tau``: e_t(τ), c_t(τ) and τ* (mean e_t on val ≈ 4).
- ``covariates``: one row per **predicted** token (position t's statistics belong to x_{t+1}, the row with
  ``abs_index`` = t + 1), joined to G20's per-token bits on (``piece_id``, ``abs_index``).
- ``fit_h5``: OLS of z(e) on Pitch tokens with piece fixed effects absorbed by within-piece demeaning; CR1 errors
  clustered by album and the wild cluster bootstrap-t (Rademacher by album, null imposed), computed by
  recombining per-cluster score contributions, so no replication refits.
- ``placebo_h5``: circularly shifted HCDF per piece, refitted (Frisch–Waugh on the same design).
- ``h5_decision``, ``matched_gap``, ``secondary_h5``.

``piece`` is the store row position (P11); ``group`` the album (``store.pieces.iloc[piece]["group"]``).
"""
from contextlib import nullcontext
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats as sps

from .corpus import NoteStore, TokenStore
from .data import collate_eval, eval_windows
from .evaluate import piece_groups
from .music_metrics import TICK_MS, chord_degree, estimate_chords, harmonic_change_peaks, hcdf, onset_groups
from .notes import quantize
from .tokenizer import DUR, PITCH, SPECIAL, TIME, VEL, Tok

TYPE_NAMES = {SPECIAL: "special", TIME: "time", PITCH: "pitch", VEL: "vel", DUR: "dur"}
HCDF_FRAME_MS = 50
GROUP_TOL_TICKS = 3     # onset groups with 30 ms tolerance
CHORD_DONE_TICKS = 3    # "chord done": the next note is more than 30 ms after the group's first onset
CONTINUOUS = ["g20_bits", "log_freq", "pos", "density_2s", "polyphony", "register"]  # standardized, with hcdf
UNSCALED = ["post_silence", "first_in_group", "n_in_group"]
HUGINN_TAUS = {"5e-4": 5e-4, "1e-3": 1e-3}

# Every analyst choice that affects the confirmatory H5 number (copied into h5.json and the preregistration).
H5_ANALYSIS_CHOICES: dict[str, str] = {
    "sample": "Pitch-token rows (predicted token x_{t+1} is a Pitch) of PiJAMA-test, Lr-FT seed 0, teacher forcing "
              "up to r_max = 16; e_t = min{i >= 2 : KL(p_i || p_{i-1}) < tau*}, else 16; tau* from PiJAMA-val "
              "(mean e_t = 4)",
    "attribution": "position t's statistics belong to the predicted token x_{t+1} (row abs_index = t + 1)",
    "missing": "rows with any missing regressor (e.g. no G20 per-token bits) are dropped; coverage = kept / Pitch "
               "rows is reported",
    "standardization": "z(e) and the continuous covariates are z-scored over the kept Pitch rows before the piece "
                       "fixed effects are absorbed (within-piece demeaning)",
    "regressors": "z: hcdf, g20_bits, log_freq, pos, density_2s, polyphony, register; unscaled: post_silence, "
                  "first_in_group, n_in_group; decile dummies of entropy and surprise at r_max (deciles within "
                  "token type, so over Pitch rows here); piece fixed effects",
    "hcdf": "HCDF (50 ms frames, chroma velocity-weighted, sigma 200 ms) of the stored notes quantized to 10 ms; "
            "value = the single 50 ms frame containing the note onset",
    "onset_groups": "30 ms tolerance: a group starts at a note more than 3 ticks after the group's first onset",
    "first_in_group": "the note is the group's first in (onset, pitch) order: earliest onset, lowest pitch on ties",
    "n_in_group": "number of notes in the note's onset group",
    "post_silence": "the note's onset-group IOI (from the previous group's first onset) >= the piece's 95th "
                    "percentile of group IOIs; the first group counts as 0",
    "polyphony": "notes sounding at the onset time t (onset <= t < onset + dur), the note itself included",
    "density_2s": "onsets within +-1 s of t, divided by 2 s",
    "register": "mean pitch of the onsets within +-1 s of t",
    "log_freq": "log add-one relative frequency of the token in PiJAMA-train",
    "cluster_se": "CR1 clustered by album: G/(G-1)*(N-1)/(N-K), K = non-absorbed regressors (piece FE are nested in "
                  "albums and not counted); CI with t(G-1) as reference",
    "p_wcb": "wild cluster bootstrap-t, null imposed (restricted fit without hcdf), Rademacher weights per album, "
             "n_wcb = 9999, seed 0, two-sided: mean(|t*| >= |t|)",
    "placebo": "99 circular shifts of each piece's HCDF series, uniform integer frame shift in "
               "[ceil(5 s / 50 ms), T - ceil(5 s / 50 ms)] (pieces too short: uniform nonzero shift), seed 0; "
               "p_perm = (1 + #(coef_placebo >= coef_real)) / 100",
    "decision": "passes iff HCDF validation passed, coef_hcdf >= 0.05, p_wcb < 0.05 and p_perm <= 0.05; Lr ignoring "
                "recurrence -> no interpretable",
}


# ---------------------------------------------------------------- per-iteration statistics


def _device(model) -> torch.device:
    p = next(iter(model.parameters()), None)
    return p.device if p is not None else torch.device("cpu")


@torch.no_grad()
def iterate_stats(model, store: TokenStore, piece_ids, r_max: int = 16, seq_len: int = 2048, stride: int = 1024,
                  micro_bs: int = 4, pad: int = 0) -> dict[str, np.ndarray]:
    """Teacher-forced statistics of every scored target at iterations 1..r_max (nats).

    Windows as in ``evaluate_pieces`` (each target 1..L−1 of each piece scored once). Returns ``kl``
    [N, r_max−1] (column j: KL(p_{j+2} ‖ p_{j+1})), ``kl_final`` [N, r_max] (column j: KL(p_{r_max} ‖ p_{j+1})),
    ``nll`` and ``ent`` [N, r_max], and ``target``, ``pos`` (index of the target in its window = context length),
    ``piece`` (store row) and ``abs_index`` (index of the target in the piece). The KLs are computed on the fly;
    no logits are kept. ``pad`` (the tokenizer's PAD id) only fills unscored positions past a window's end.
    """
    piece_ids = np.asarray(piece_ids, dtype=np.int64)
    jobs = []
    for pid in piece_ids:
        seq = np.asarray(store.get(int(pid))).astype(np.int64)
        for k, (w, s) in enumerate(eval_windows(seq, seq_len=seq_len, stride=stride)):
            jobs.append((int(pid), k * stride, w, s))
    was_training = model.training
    model.eval()
    dev = _device(model)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    out = {k: [] for k in ("kl", "kl_final", "nll", "ent", "target", "pos", "piece", "abs_index")}
    try:
        for i in range(0, len(jobs), micro_bs):
            chunk = jobs[i:i + micro_bs]
            ids, _, mask = collate_eval([(w, s) for _, _, w, s in chunk], pad=pad, seq_len=seq_len)
            ids, mask = ids.to(dev), mask.to(dev)
            with amp:
                logits = model(ids[:, :-1], r_max, readout="all")
            b_idx, t_idx = torch.nonzero(mask, as_tuple=True)
            tgt = ids[:, 1:][b_idx, t_idx]
            lp_last = F.log_softmax(logits[-1][b_idx, t_idx].float(), dim=-1)
            p_last = lp_last.exp()
            kl, klf, nll, ent = [], [], [], []
            lp_prev = None
            for it in range(r_max):
                lp = lp_last if it == r_max - 1 else F.log_softmax(logits[it][b_idx, t_idx].float(), dim=-1)
                p = lp.exp()
                if lp_prev is not None:
                    kl.append((p * (lp - lp_prev)).sum(-1).clamp_min(0.0))
                klf.append((p_last * (lp_last - lp)).sum(-1).clamp_min(0.0))
                nll.append(-lp.gather(1, tgt[:, None])[:, 0])
                ent.append(-(p * lp).sum(-1))
                lp_prev = lp
            del logits
            stack = (lambda xs, n: torch.stack(xs, 1).cpu().numpy().astype(np.float32) if xs
                     else np.zeros((len(tgt), n), np.float32))
            out["kl"].append(stack(kl, r_max - 1))
            out["kl_final"].append(stack(klf, r_max))
            out["nll"].append(stack(nll, r_max))
            out["ent"].append(stack(ent, r_max))
            b, t = b_idx.cpu().numpy(), t_idx.cpu().numpy()
            out["target"].append(tgt.cpu().numpy().astype(np.int64))
            out["pos"].append((t + 1).astype(np.int64))
            out["piece"].append(np.array([c[0] for c in chunk], dtype=np.int64)[b])
            out["abs_index"].append(np.array([c[1] for c in chunk], dtype=np.int64)[b] + t + 1)
    finally:
        model.train(was_training)
    shapes = {"kl": (0, r_max - 1), "kl_final": (0, r_max), "nll": (0, r_max), "ent": (0, r_max)}
    return {k: (np.concatenate(v) if v else np.zeros(shapes.get(k, (0,)), np.float32 if k in shapes else np.int64))
            for k, v in out.items()}


def exit_depth(kl, tau: float) -> np.ndarray:
    """e(τ) = min{i ≥ 2 : KL(p_i ‖ p_{i−1}) < τ}, or r_max = kl.shape[1] + 1 if it never holds."""
    kl = np.asarray(kl)
    below = kl < tau
    return np.where(below.any(1), below.argmax(1) + 2, kl.shape[1] + 1).astype(np.int64)


def convergence_depth(kl_final, tau: float) -> np.ndarray:
    """c(τ) = min{i : KL(p_{r_max} ‖ p_i) < τ}, or r_max if it never holds (it holds at r_max for τ > 0)."""
    kl_final = np.asarray(kl_final)
    below = kl_final < tau
    return np.where(below.any(1), below.argmax(1) + 1, kl_final.shape[1]).astype(np.int64)


def calibrate_tau(kl_val, target_mean: float = 4.0, iters: int = 200) -> float:
    """τ such that the mean exit depth on ``kl_val`` is ≈ ``target_mean``: bisection on log τ (the mean depth is
    non-increasing in τ). Returns the geometric midpoint of the final bracket."""
    kl = np.asarray(kl_val, dtype=np.float64)
    r_max = kl.shape[1] + 1
    if not 2 <= target_mean <= r_max:
        raise ValueError(f"target_mean {target_mean} outside [2, {r_max}]")
    pos = kl[kl > 0]
    lo = np.log(pos.min() / 10) if pos.size else np.log(1e-30)  # every KL >= lo: mean depth = r_max (or close)
    hi = np.log(kl.max() * 10 + 1e-30)                            # every KL < hi: mean depth = 2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if exit_depth(kl, np.exp(mid)).mean() > target_mean:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return float(np.exp(0.5 * (lo + hi)))


# ---------------------------------------------------------------- covariates


def piece_hcdf(notes_store: NoteStore, pid: int) -> np.ndarray:
    """HCDF (50 ms frames) of a piece from its stored notes, quantized to 10 ms ticks as the tokens were."""
    return hcdf(quantize(notes_store.get(int(pid))), frame_ms=HCDF_FRAME_MS)


def hcdf_at(h: np.ndarray, ticks, shift_frames: int = 0) -> np.ndarray:
    """HCDF value at each time (10 ms ticks), with the series circularly shifted by ``shift_frames``."""
    f = np.minimum(np.asarray(ticks, dtype=np.int64) * TICK_MS // HCDF_FRAME_MS, len(h) - 1)
    return h[(f - shift_frames) % len(h)] if len(h) else np.full(len(f), np.nan)


def _deciles(x: pd.Series, by: pd.Series) -> np.ndarray:
    """Decile 0..9 of ``x`` within each level of ``by`` (ties broken by order)."""
    r = x.groupby(by).rank(method="first")
    n = x.groupby(by).transform("size")
    return np.minimum(((r - 1) * 10 // n).to_numpy(), 9).astype(np.int64)


def add_deciles(df: pd.DataFrame) -> pd.DataFrame:
    """Add (in place) ``entropy_dec``/``surprise_dec`` (deciles within token type, for the Pitch-only fit) and
    ``entropy_dec_all``/``surprise_dec_all`` (pooled over all rows, for contrasts that mix token types)."""
    one = pd.Series(0, index=df.index)
    for c in ("entropy", "surprise"):
        df[f"{c}_dec"] = _deciles(df[c], df["type"])
        df[f"{c}_dec_all"] = _deciles(df[c], one)
    return df


def _train_log_freq(store: TokenStore, vocab: int) -> np.ndarray:
    counts = np.zeros(vocab, dtype=np.float64)
    for i in store.ids("train"):
        counts += np.bincount(np.asarray(store.get(int(i))).astype(np.int64), minlength=vocab)[:vocab]
    return np.log((counts + 1) / (counts.sum() + vocab))


def _piece_rows(seq: np.ndarray, a: np.ndarray, tok: Tok, q: np.ndarray, h: np.ndarray) -> dict:
    """Covariates of the predicted tokens ``seq[a]`` of one piece; ``q`` its quantized notes (sorted)."""
    types = tok.type_of[seq]
    is_pitch = types == PITCH
    cursor = np.cumsum(np.where(types == TIME, tok.ticks_of[seq], 0))  # time after each token (shift applied)
    n_pitch_through = np.cumsum(is_pitch)
    on_tok = cursor[is_pitch]
    if len(on_tok) != len(q) or (on_tok != q["onset"]).any() or (tok.pitch_of[seq[is_pitch]] != q["pitch"]).any():
        raise ValueError("token stream and note store disagree (row order or quantization)")
    # note of each token: Pitch/Velocity/Duration -> its own note; TimeShift/special -> the next note
    note = np.where(np.isin(types, [PITCH, VEL, DUR]), n_pitch_through - 1, n_pitch_through)
    n_notes = len(q)
    t = cursor[a]
    k = note[a]
    has = k < n_notes
    kk = np.minimum(k, max(n_notes - 1, 0))
    on = q["onset"].astype(np.int64)
    off = on + q["dur"].astype(np.int64)
    pitch = q["pitch"].astype(np.float64)
    nan = np.full(len(a), np.nan)

    lo, hi = np.searchsorted(on, t - 100, "left"), np.searchsorted(on, t + 100, "right")
    density = (hi - lo) / 2.0
    cs = np.r_[0.0, np.cumsum(pitch)]
    with np.errstate(invalid="ignore", divide="ignore"):
        register = np.where(hi > lo, (cs[hi] - cs[lo]) / (hi - lo), np.nan)
    polyphony = (np.searchsorted(on, t, "right") - np.searchsorted(np.sort(off), t, "right")).astype(np.float64)

    g = onset_groups(q, tol_ticks=GROUP_TOL_TICKS)
    starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1] if n_notes else np.zeros(0, np.int64)
    g_on = on[starts]
    g_size = np.bincount(g) if n_notes else np.zeros(0, np.int64)
    ioi = np.r_[np.nan, np.diff(g_on)].astype(np.float64)
    thr = np.nanpercentile(ioi, 95) if np.isfinite(ioi).any() else np.inf
    post_sil_g = (ioi >= thr).astype(np.float64)
    first = np.zeros(n_notes, dtype=bool)
    first[starts] = True

    peaks = np.zeros(len(h), dtype=bool)
    pk = harmonic_change_peaks(h)
    for d in (-1, 0, 1):  # a peak within ±1 frame (±50 ms) of the token's time
        peaks[np.clip(pk + d, 0, max(len(h) - 1, 0))] = True
    frame = np.minimum(t * TICK_MS // HCDF_FRAME_MS, len(h) - 1)

    chords = estimate_chords(q)
    c_start = np.array([c[0] for c in chords])
    degree = np.full(len(a), None, dtype=object)
    for j in np.flatnonzero(types[a] == PITCH):
        ci = np.searchsorted(c_start, on[k[j]] * TICK_MS / 1000.0, side="right") - 1
        degree[j] = chord_degree(int(pitch[k[j]]), chords[ci][1], chords[ci][2]) if ci >= 0 else "non_chord"

    after_dur = types[a - 1] == DUR
    cur = note[a - 1]  # the Duration's note
    nxt_ok = after_dur & (cur + 1 < n_notes)
    chord_done = nan.copy()
    ci = np.minimum(cur, max(n_notes - 1, 0))
    nxt = np.minimum(cur + 1, max(n_notes - 1, 0))
    chord_done[nxt_ok] = (on[nxt[nxt_ok]] - g_on[g[ci[nxt_ok]]] > CHORD_DONE_TICKS).astype(np.float64)

    def at_note(v):
        return np.where(has, np.asarray(v, dtype=np.float64)[kk] if n_notes else nan, np.nan)

    return dict(time_tick=t, density_2s=density, polyphony=polyphony, register=register,
                hcdf=hcdf_at(h, t), hcdf_peak=peaks[frame] if len(h) else np.zeros(len(a), bool),
                post_silence=at_note(post_sil_g[g] if n_notes else []),
                first_in_group=at_note(first), n_in_group=at_note(g_size[g] if n_notes else []),
                chord_done=chord_done, chord_degree=degree)


def covariates(stats: dict, store: TokenStore, notes_store: NoteStore, tok: Tok, g20_tokens: pd.DataFrame,
               tau: float | None = None) -> pd.DataFrame:
    """One row per predicted token (the statistics of position t belong to x_{t+1}, row ``abs_index`` = t + 1).

    Columns: ``type, entropy, surprise, entropy_dec, surprise_dec, g20_bits, log_freq, pos, density_2s, polyphony,
    register, hcdf, post_silence, first_in_group, n_in_group, chord_done, chord_degree, piece, group`` plus
    ``entropy_dec_all, surprise_dec_all, abs_index, target, time_tick, hcdf_peak`` and, with ``tau``, ``e`` (exit depth) and ``c`` (convergence depth).

    - entropy / surprise: H and NLL at r_max (nats); ``*_dec`` deciles within token type, ``*_dec_all`` pooled;
    - g20_bits: G20's bits on the same target (NaN where ``g20_tokens`` has no row); log_freq: log relative
      frequency of the token in the store's train split (add-one);
    - time_tick: time cursor at the token (after its shift for a TimeShift); the note of a Pitch/Velocity/
      Duration token is its own, that of a TimeShift (or special) token the next one;
    - density_2s: onsets per second in ±1 s; polyphony: notes sounding at the time; register: mean pitch of the
      onsets in ±1 s; hcdf: HCDF at the time (stored notes, quantized); hcdf_peak: an HCDF peak within ±1 frame;
    - post_silence: the note's onset group follows an IOI >= the piece's 95th percentile of group IOIs;
      first_in_group / n_in_group: onset groups with 30 ms tolerance (``onset_groups(tol_ticks=3)``);
    - chord_done (only for the decision after a Duration token): the next note is > 30 ms after the first onset
      of the Duration note's group; chord_degree (Pitch rows): role in the estimated 1 s chord (exploratory).
    """
    piece = np.asarray(stats["piece"], dtype=np.int64)
    a = np.asarray(stats["abs_index"], dtype=np.int64)
    target = np.asarray(stats["target"], dtype=np.int64)
    ent = np.asarray(stats["ent"])[:, -1].astype(np.float64)
    nll = np.asarray(stats["nll"])[:, -1].astype(np.float64)
    types = pd.Series([TYPE_NAMES[int(x)] for x in tok.type_of[target]], dtype=object)
    df = pd.DataFrame({"piece": piece, "abs_index": a, "target": target, "type": types,
                       "entropy": ent, "surprise": nll, "pos": np.asarray(stats["pos"], dtype=np.int64)})
    add_deciles(df)
    if tau is not None:
        df["e"] = exit_depth(stats["kl"], tau)
        df["c"] = convergence_depth(stats["kl_final"], tau)
    df["log_freq"] = _train_log_freq(store, tok.vocab_size)[target]
    df["group"] = piece_groups(store)[piece]

    parts = {}
    for pid in np.unique(piece):
        rows = np.flatnonzero(piece == pid)
        seq = np.asarray(store.get(int(pid))).astype(np.int64)
        q = quantize(notes_store.get(int(pid)))
        parts[int(pid)] = (rows, _piece_rows(seq, a[rows], tok, q, piece_hcdf(notes_store, pid)))
    cols = ["time_tick", "density_2s", "polyphony", "register", "hcdf", "hcdf_peak", "post_silence",
            "first_in_group", "n_in_group", "chord_done", "chord_degree"]
    for c in cols:
        vals = np.empty(len(df), dtype=object if c == "chord_degree" else np.float64)
        for rows, d in parts.values():
            vals[rows] = d[c]
        df[c] = vals
    df["time_tick"] = df["time_tick"].astype(np.int64)
    df["hcdf_peak"] = df["hcdf_peak"].astype(bool)

    g20 = g20_tokens[["piece_id", "abs_index", "target", "bits"]].rename(
        columns={"piece_id": "piece", "target": "g20_target", "bits": "g20_bits"})
    g20 = g20.astype({"piece": np.int64, "abs_index": np.int64})
    df = df.merge(g20, on=["piece", "abs_index"], how="left", validate="one_to_one")
    bad = df["g20_target"].notna() & (df["g20_target"] != df["target"])
    if bad.any():
        raise ValueError(f"G20 per-token frame disagrees with the store on {int(bad.sum())} targets")
    df = df.drop(columns="g20_target")
    df["g20_bits"] = df["g20_bits"].astype(np.float64)
    return df


# ---------------------------------------------------------------- H5 regression


def _demean(M: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    M2 = M.reshape(len(M), -1)
    cnt = np.bincount(codes, minlength=n).astype(np.float64)
    means = np.stack([np.bincount(codes, weights=M2[:, j], minlength=n) for j in range(M2.shape[1])], 1)
    out = M2 - (means / cnt[:, None])[codes]
    return out.reshape(M.shape)


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 0 else x - x.mean()


def _prepare(df: pd.DataFrame, hcdf_col: str, y_col: str = "e") -> dict:
    """Pitch rows with every regressor present; demeaned z(y) and design without HCDF (piece FE absorbed)."""
    need = [y_col, hcdf_col, *CONTINUOUS, *UNSCALED, "entropy_dec", "surprise_dec", "piece", "group"]
    d = df[df["type"] == "pitch"]
    n_pitch = len(d)
    d = d[d[need].notna().all(axis=1)]
    if len(d) == 0:
        raise ValueError("no Pitch rows with complete covariates")
    pcode, pieces = pd.factorize(d["piece"])
    gcode, groups = pd.factorize(d["group"])
    npc = len(pieces)
    cols, names = [], []
    for c in CONTINUOUS:
        cols.append(_z(d[c].to_numpy(np.float64)))
        names.append(c)
    for c in UNSCALED:
        cols.append(d[c].to_numpy(np.float64))
        names.append(c)
    for c in ("entropy_dec", "surprise_dec"):
        v = d[c].to_numpy(np.int64)
        for lev in np.unique(v)[1:]:
            cols.append((v == lev).astype(np.float64))
            names.append(f"{c}[{lev}]")
    Xo = _demean(np.column_stack(cols), pcode, npc)
    keep = Xo.std(0) > 1e-10
    Xo = Xo[:, keep]
    names = [n for n, k in zip(names, keep) if k]
    y = _demean(_z(d[y_col].to_numpy(np.float64)), pcode, npc)
    # FWL pieces for the placebo: residual-maker on the demeaned design without HCDF
    XtX_o = Xo.T @ Xo
    return dict(n_pitch=n_pitch, index=d.index.to_numpy(), y=y, Xo=Xo, names=names, pcode=pcode, npc=npc, gcode=gcode,
                G=len(groups), XtX_o_inv=np.linalg.pinv(XtX_o), h_raw=d[hcdf_col].to_numpy(np.float64))


def _hcol(prep: dict, h_raw: np.ndarray) -> np.ndarray:
    return _demean(_z(h_raw), prep["pcode"], prep["npc"])


def _fwl_coef(prep: dict, h_raw: np.ndarray) -> float:
    h = _hcol(prep, h_raw)
    Xo = prep["Xo"]
    hr = h - Xo @ (prep["XtX_o_inv"] @ (Xo.T @ h))
    return float(hr @ prep["y"] / (hr @ hr))


def fit_h5(df: pd.DataFrame, hcdf_col: str = "hcdf", n_wcb: int = 9999, seed: int = 0, y_col: str = "e") -> dict:
    """Primary H5 model (PLAN §8.3) on the Pitch tokens: OLS of z(e) on z(HCDF), the standardized continuous
    covariates, ``post_silence``, ``first_in_group``, ``n_in_group`` and entropy/surprise decile dummies, with piece
    fixed effects absorbed (within-piece demeaning).

    CR1 errors clustered by album (``group``): V = G/(G−1)·(N−1)/(N−K) · A (Σ_g s_g s_gᵀ) A, with K the
    non-absorbed regressors (piece FE are nested in albums), CI with t(G − 1). ``p_wcb``: wild cluster bootstrap-t
    with the null (coef_hcdf = 0) imposed, Rademacher weights per album, ``n_wcb`` replications, two-sided:
    mean(|t*| ≥ |t|). Each replication recombines per-album scores of the restricted residuals (no refit).
    ``n_wcb = 0`` skips the bootstrap (``p_wcb`` nan).
    """
    prep = _prepare(df, hcdf_col, y_col)
    h = _hcol(prep, prep["h_raw"])
    X = np.column_stack([h, prep["Xo"]])
    y, gcode, G = prep["y"], prep["gcode"], prep["G"]
    N, K = X.shape
    A = np.linalg.pinv(X.T @ X)
    beta = A @ (X.T @ y)
    u = y - X @ beta
    S = np.zeros((G, K))
    np.add.at(S, gcode, X * u[:, None])               # per-album scores s_g = X_gᵀ u_g
    adj = G / (G - 1) * (N - 1) / (N - K) if G > 1 else np.nan
    V = adj * A @ (S.T @ S) @ A
    se = float(np.sqrt(V[0, 0]))
    t_obs = float(beta[0] / se)
    tcrit = float(sps.t.ppf(0.975, G - 1)) if G > 1 else np.nan
    out = dict(coef_hcdf=float(beta[0]), se_cr1=se, t_cr1=t_obs,
               p_cr1=float(2 * sps.t.sf(abs(t_obs), G - 1)) if G > 1 else np.nan,
               ci_lo_cr1=float(beta[0] - tcrit * se), ci_hi_cr1=float(beta[0] + tcrit * se),
               p_wcb=float("nan"), n_wcb=int(n_wcb), n=int(N), n_clusters=int(G), n_pieces=int(prep["npc"]),
               n_pitch_rows=int(prep["n_pitch"]), coverage=float(N / prep["n_pitch"]),
               coefs={n: float(b) for n, b in zip(prep["names"], beta[1:]) if "[" not in n},
               se_coefs={n: float(np.sqrt(V[j + 1, j + 1])) for j, n in enumerate(prep["names"]) if "[" not in n})
    if n_wcb > 0 and G > 1:
        out["p_wcb"] = _wcb_pvalue(X, y, gcode, G, A, adj, t_obs, n_wcb, seed)
    return out


def _wcb_pvalue(X, y, gcode, G, A, adj, t_obs, n_wcb, seed) -> float:
    """Wild cluster bootstrap-t for coefficient 0 with the null imposed (restricted fit without column 0).

    With y* = X_r β_r + w_g ũ_g: β*_0 = Σ_g w_g α_g with α_g = qᵀ c_g (q = row 0 of A, c_g = X_gᵀ ũ_g), and the
    bootstrap score projections are qᵀ s*_g = w_g α_g − qᵀ M_g A C w (M_g = X_gᵀ X_g), so t* is a function of w only.
    """
    Xr = X[:, 1:]
    br = np.linalg.lstsq(Xr, y, rcond=None)[0] if Xr.shape[1] else np.zeros(0)
    ur = y - Xr @ br
    K = X.shape[1]
    C = np.zeros((G, K))
    np.add.at(C, gcode, X * ur[:, None])               # rows: c_gᵀ
    q = A[0]
    alpha = C @ q                                      # (G,)
    AC = A @ C.T                                       # (K, G)
    B = np.empty((G, G))
    for g in range(G):
        Xg = X[gcode == g]
        B[g] = q @ (Xg.T @ Xg) @ AC
    rng = np.random.default_rng(seed)
    hits = 0
    for s in range(0, n_wcb, 4096):
        W = rng.choice(np.array([-1.0, 1.0]), size=(min(4096, n_wcb - s), G))
        num = W @ alpha
        Z = W * alpha - W @ B.T
        se = np.sqrt(adj * (Z ** 2).sum(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            tb = num / se
        hits += int((np.abs(tb) >= abs(t_obs) - 1e-12).sum())
    return hits / n_wcb


def placebo_h5(df: pd.DataFrame, notes_store, n: int = 99, min_shift_s: float = 5.0, seed: int = 0,
               hcdf_col: str = "hcdf") -> dict:
    """Permutation placebo: HCDF circularly shifted within each piece by a uniform shift in [5 s, L − 5 s]
    (L = the piece's HCDF length; pieces with L <= 2·min_shift get a uniform nonzero shift), recomputed at each
    row's ``time_tick`` and refitted with the same design. p_perm = (1 + #(coef_placebo ≥ coef_real)) / (n + 1).
    """
    prep = _prepare(df, hcdf_col)
    real = _fwl_coef(prep, prep["h_raw"])
    rows = df.loc[prep["index"]]
    piece = rows["piece"].to_numpy(np.int64)
    ticks = rows["time_tick"].to_numpy(np.int64)
    by_piece = {int(p): (np.flatnonzero(piece == p), piece_hcdf(notes_store, p)) for p in np.unique(piece)}
    rng = np.random.default_rng(seed)
    lo = int(np.ceil(min_shift_s * 1000 / HCDF_FRAME_MS))
    coefs = []
    for _ in range(n):
        h = np.empty(len(rows))
        for p, (idx, series) in by_piece.items():
            T = len(series)
            shift = int(rng.integers(lo, T - lo + 1)) if T - lo >= lo else int(rng.integers(1, max(T, 2)))
            h[idx] = hcdf_at(series, ticks[idx], shift)
        coefs.append(_fwl_coef(prep, h))
    coefs = np.asarray(coefs)
    return dict(coef_real=real, coefs=coefs.tolist(), p_perm=float((1 + (coefs >= real).sum()) / (n + 1)),
                n=int(n), min_shift_s=float(min_shift_s), seed=int(seed))


def h5_decision(fit: dict, placebo: dict, hcdf_valid: bool, recurrence_ok: bool,
                mode: Literal["confirmatory", "exploratory"], min_coef: float = 0.05) -> dict:
    """H5 verdict (PLAN §8.3): HCDF validated by contrast, coef_hcdf ≥ ``min_coef`` with p_wcb < 0.05, and
    p_perm ≤ 0.05. Lr ignoring recurrence (§7.6) makes it "no interpretable" (``passes`` None); a failed HCDF
    validation also labels it "no interpretable", with ``passes`` False. ``mode`` only changes the label."""
    if not recurrence_ok:
        return dict(passes=None, failing=["recurrence ignored"], label="no interpretable", mode=mode)
    failing = []
    if not hcdf_valid:
        failing.append("hcdf validation failed")
    if not fit["coef_hcdf"] >= min_coef:
        failing.append(f"coef < {min_coef:g}")
    if not fit["p_wcb"] < 0.05:
        failing.append("p_wcb >= 0.05")
    if not placebo["p_perm"] <= 0.05:
        failing.append("p_perm > 0.05")
    passes = not failing
    label = "no interpretable" if not hcdf_valid else f"{mode}: {'passes' if passes else 'fails'}"
    return dict(passes=passes, failing=failing, label=label, mode=mode)


# ---------------------------------------------------------------- descriptive and secondary analyses


def _stratified_diff(d: pd.DataFrame, flag, strata: list[str], col: str = "e") -> dict:
    """Mean of ``col`` where ``flag`` minus where not, within strata that have both, weighted by flagged rows."""
    d = d.assign(_f=np.asarray(flag, dtype=bool))
    diffs, weights, n_strata = [], [], 0
    for _, g in d.groupby(strata):
        a, b = g.loc[g["_f"], col], g.loc[~g["_f"], col]
        if len(a) and len(b):
            diffs.append(a.mean() - b.mean())
            weights.append(len(a))
            n_strata += 1
    gap = float(np.average(diffs, weights=weights)) if diffs else float("nan")
    return dict(gap=gap, n_flag=int(d["_f"].sum()), n_rest=int((~d["_f"]).sum()), n_strata=n_strata,
                raw=float(d.loc[d["_f"], col].mean() - d.loc[~d["_f"], col].mean()) if len(d) else float("nan"))


def matched_gap(df: pd.DataFrame, col: str = "e") -> dict:
    """Mean e (iterations) of Pitch tokens at HCDF peaks minus off peaks, matched by entropy decile ×
    first_in_group (weights: peak tokens per stratum)."""
    d = df[(df["type"] == "pitch") & df[col].notna()]
    r = _stratified_diff(d, d["hcdf_peak"], ["entropy_dec", "first_in_group"], col)
    return dict(gap=r["gap"], raw_gap=r["raw"], n_peak=r["n_flag"], n_off=r["n_rest"], n_strata=r["n_strata"])


def secondary_h5(df: pd.DataFrame) -> dict:
    """Exploratory contrasts of e (PLAN §8.3), each also matched by entropy decile (within-type deciles for the
    Pitch-only contrasts, pooled deciles for those that mix token types): post-silence Pitch tokens,
    TimeShift vs Pitch tokens, chord done vs not (decisions after a Duration), chord tones vs non-chord tones,
    guide tones (third/seventh) vs other chord tones, and the convergence depth c_t (its matched HCDF gap,
    mean by type and correlation with e)."""
    out = {}
    pitch = df[df["type"] == "pitch"]
    out["post_silence"] = _stratified_diff(pitch, pitch["post_silence"] == 1, ["entropy_dec"])
    tp = df[df["type"].isin(["time", "pitch"])]
    out["time_tokens"] = _stratified_diff(tp, tp["type"] == "time", ["entropy_dec_all"])
    cd = df[df["chord_done"].notna()]
    out["chord_done"] = _stratified_diff(cd, cd["chord_done"] == 1, ["entropy_dec_all"])
    deg = pitch[pitch["chord_degree"].notna()]
    out["chord_tone"] = _stratified_diff(deg, deg["chord_degree"] != "non_chord", ["entropy_dec"])
    ct = deg[deg["chord_degree"] != "non_chord"]
    out["guide_tones"] = _stratified_diff(ct, ct["chord_degree"].isin(["third", "seventh"]), ["entropy_dec"])
    conv = {"mean_e_by_type": df.groupby("type")["e"].mean().to_dict()}
    if "c" in df:
        conv["matched_gap_c"] = matched_gap(df, col="c")
        conv["mean_c_by_type"] = df.groupby("type")["c"].mean().to_dict()
        conv["corr_e_c"] = float(np.corrcoef(df["e"], df["c"])[0, 1]) if len(df) > 1 else float("nan")
    out["convergence"] = conv
    return out
