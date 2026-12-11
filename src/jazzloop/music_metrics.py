"""Grid-free music metrics on QNOTE arrays (10 ms ticks): HCDF and its downbeat validation, onset groups,
template chords, per-clip metrics and distribution comparisons (PLAN §8.3, §8.4).

HCDF (Harte, Sandler and Gasser 2006), ported from the critic's round-2 ``notes/research/scripts_critic/hcdf_jtd.py``
(the contrast follows ``hcdf_jtd_paired.py``, which gave +0.076): velocity-weighted chroma
counting each note in every frame it sounds, Gaussian smoothing over time (zero padded, truncated at ±3σ), L1
normalization, 6-D tonal centroid with radii 1, 1 and 0.5 (fifths, minor thirds, major thirds; silent frames map to
the origin) and HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖ (0 at both ends).
"""
from collections import Counter
from typing import Literal

import numpy as np
from scipy.ndimage import convolve1d
from scipy.stats import gaussian_kde, wasserstein_distance

TICK_MS = 10

_L = np.arange(12)
PHI = np.array([np.sin(_L * 7 * np.pi / 6), np.cos(_L * 7 * np.pi / 6),
                np.sin(_L * 3 * np.pi / 2), np.cos(_L * 3 * np.pi / 2),
                0.5 * np.sin(_L * 2 * np.pi / 3), 0.5 * np.cos(_L * 2 * np.pi / 3)])  # (6, 12)

# Chord templates: intervals listed as (root, third, fifth, seventh).
CHORD_TEMPLATES = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10),
                   "maj7": (0, 4, 7, 11), "m7b5": (0, 3, 6, 10), "dim7": (0, 3, 6, 9)}
_ROLES = ("root", "third", "fifth", "seventh")


# ---------------------------------------------------------------- chroma and HCDF


def _frames(q, frame_ms: int):
    """(start frame, end frame) per note: a note covers [start, max(start + 1, end)), as in the reference."""
    on = q["onset"].astype(np.int64) * TICK_MS
    off = on + q["dur"].astype(np.int64) * TICK_MS
    a = on // frame_ms
    return a, np.maximum(a + 1, off // frame_ms)


def chroma(q, frame_ms: int = 50) -> np.ndarray:
    """Velocity-weighted chroma (T, 12): every frame a note sounds in gets its velocity in its pitch class.

    T = last offset frame + 2 (0 rows for an empty clip).
    """
    if len(q) == 0:
        return np.zeros((0, 12))
    a, b = _frames(q, frame_ms)
    off_ms = (q["onset"].astype(np.int64) + q["dur"].astype(np.int64)) * TICK_MS
    T = int(off_ms.max() // frame_ms) + 2  # as the reference: last offset frame + 2 (>= every note's end frame + 1)
    diff = np.zeros((T + 1, 12))
    pc = q["pitch"].astype(np.int64) % 12
    v = q["vel"].astype(np.float64)
    np.add.at(diff, (a, pc), v)
    np.add.at(diff, (b, pc), -v)
    return np.cumsum(diff, axis=0)[:T]


def _gauss_kernel(sigma_frames: float) -> np.ndarray:
    h = int(round(3 * sigma_frames))
    k = np.exp(-0.5 * (np.arange(-h, h + 1) / sigma_frames) ** 2)
    return k / k.sum()


def tonal_centroid(q, frame_ms: int = 50, sigma_ms: float = 200) -> np.ndarray:
    """ζ (T, 6): smoothed, L1-normalized chroma projected on the Harte tonal centroid."""
    ch = chroma(q, frame_ms)
    if len(ch) == 0:
        return np.zeros((0, 6))
    ch = convolve1d(ch, _gauss_kernel(sigma_ms / frame_ms), axis=0, mode="constant", cval=0.0)
    s = ch.sum(1, keepdims=True)
    return np.where(s > 0, (ch / np.where(s > 0, s, 1.0)) @ PHI.T, 0.0)


def hcdf(q, frame_ms: int = 50, sigma_ms: float = 200) -> np.ndarray:
    """HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖ per frame of ``frame_ms``; 0 at the first and last frame."""
    z = tonal_centroid(q, frame_ms, sigma_ms)
    h = np.zeros(len(z))
    if len(z) > 2:
        h[1:-1] = np.linalg.norm(z[2:] - z[:-2], axis=1)
    return h


def harmonic_change_peaks(h, pct: float = 80) -> np.ndarray:
    """Frames that are local maxima (> left, >= right) and above the ``pct`` percentile of ``h``."""
    h = np.asarray(h, dtype=np.float64)
    if len(h) < 3:
        return np.zeros(0, dtype=np.int64)
    thr = np.percentile(h, pct)
    m = (h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]) & (h[1:-1] > thr)
    return np.flatnonzero(m) + 1


def _with_pitch_classes(q, pitch_classes):
    if pitch_classes is None:
        return q
    pcs = np.asarray(pitch_classes)
    if len(pcs) != len(q):
        raise ValueError(f"{len(pcs)} pitch classes for {len(q)} notes")
    out = q.copy()
    out["pitch"] = pcs % 12  # only the pitch class enters the chroma
    return out


def hcdf_downbeat_ratio(q, downbeats_s, span_s, tol_ms: float = 150, pct: float = 80, pitch_classes=None,
                        frame_ms: int = 50, sigma_ms: float = 200) -> dict:
    """Peak rate per frame within ±``tol_ms`` of a downbeat vs outside, inside the beat span ``span_s``.

    Peaks are computed on the HCDF restricted to the span (its percentile is the span's). With ``pitch_classes``,
    those pitch classes replace the real ones (same onsets, durations and velocities). ``ratio`` is
    rate_in / rate_out (inf when there are peaks only near downbeats, nan with no peaks at all).
    """
    h = hcdf(_with_pitch_classes(q, pitch_classes), frame_ms, sigma_ms)
    fr = frame_ms / 1000.0
    t = np.arange(len(h)) * fr
    span = (t >= span_s[0]) & (t <= span_s[1])
    near = np.zeros(len(h), dtype=bool)
    tol = tol_ms / 1000.0
    for b in np.asarray(downbeats_s, dtype=np.float64):
        lo, hi = max(0, int((b - tol) / fr)), int((b + tol) / fr) + 1
        if hi > 0:
            near[lo:hi] = True
    hs, ns = h[span], near[span]
    pk = np.zeros(len(hs), dtype=bool)
    pk[harmonic_change_peaks(hs, pct)] = True
    c = dict(peaks_in=int(pk[ns].sum()), frames_in=int(ns.sum()), peaks_out=int(pk[~ns].sum()),
             frames_out=int((~ns).sum()))
    r_in = c["peaks_in"] / c["frames_in"] if c["frames_in"] else np.nan
    r_out = c["peaks_out"] / c["frames_out"] if c["frames_out"] else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = float(np.float64(r_in) / np.float64(r_out))
    return dict(ratio=ratio, rate_in=float(r_in), rate_out=float(r_out), **c)


_COUNT_KEYS = ("peaks_in", "frames_in", "peaks_out", "frames_out")


def _pooled_ratio(c):
    """c (..., 4) summed counts -> (peaks_in / frames_in) / (peaks_out / frames_out)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (c[..., 0] / c[..., 1]) / (c[..., 2] / c[..., 3])


def hcdf_contrast(pieces, n_shuffles: int = 20, n_boot: int = 10_000, seed: int = 0, tol_ms: float = 150,
                  pct: float = 80) -> dict:
    """Contrast validation of HCDF (PLAN §8.3).

    ``pieces``: list of (QNOTE notes, downbeats in s, (beat_start_s, beat_end_s), pianist). ``ratio_real`` is the
    pooled downbeat ratio with the real pitches; ``ratio_shuffled`` the mean over ``n_shuffles`` realizations
    with each note's pitch class drawn uniformly at random (same onsets, durations and velocities);
    ``contrast`` their difference, with a 95 % percentile CI from ``n_boot`` bootstrap resamples of pianists
    (the shuffles are kept fixed; resamples with a nan/inf contrast are dropped and counted in ``n_boot_dropped``).
    ``passes`` = lo > 0.
    """
    rng = np.random.default_rng(seed)
    real, shuf, pianist = [], [], []
    for q, db, span, who in pieces:
        r = hcdf_downbeat_ratio(q, db, span, tol_ms=tol_ms, pct=pct)
        real.append([r[k] for k in _COUNT_KEYS])
        row = []
        for _ in range(n_shuffles):
            s = hcdf_downbeat_ratio(q, db, span, tol_ms=tol_ms, pct=pct, pitch_classes=rng.integers(0, 12, len(q)))
            row.append([s[k] for k in _COUNT_KEYS])
        shuf.append(row)
        pianist.append(str(who))
    real = np.asarray(real, dtype=np.float64).reshape(-1, 4)            # (P, 4)
    shuf = np.asarray(shuf, dtype=np.float64).reshape(len(real), n_shuffles, 4)  # (P, S, 4)
    keys, gid = np.unique(np.asarray(pianist), return_inverse=True)
    G = len(keys)
    g_real = np.zeros((G, 4))
    np.add.at(g_real, gid, real)
    g_shuf = np.zeros((G, n_shuffles, 4))
    np.add.at(g_shuf, gid, shuf)

    ratio_real = float(_pooled_ratio(real.sum(0)))
    ratio_shuffled = float(np.mean(_pooled_ratio(shuf.sum(0))))
    contrast = ratio_real - ratio_shuffled

    brng = np.random.default_rng([seed, 1])
    diffs = np.empty(n_boot)
    chunk = 1000
    for s in range(0, n_boot, chunk):
        n = min(chunk, n_boot - s)
        pick = brng.integers(0, G, (n, G))
        w = np.zeros((n, G))
        np.add.at(w, (np.repeat(np.arange(n), G), pick.ravel()), 1.0)
        br = _pooled_ratio(w @ g_real)                                      # (n,)
        bs = _pooled_ratio(np.einsum("bg,gsk->bsk", w, g_shuf)).mean(1)     # (n,)
        diffs[s:s + n] = br - bs
    finite = np.isfinite(diffs)
    n_dropped = int((~finite).sum())  # resamples whose pooled ratio is nan/inf (no frames or peaks outside)
    lo, hi = ((float(x) for x in np.percentile(diffs[finite], [2.5, 97.5])) if finite.any()
              else (float("nan"), float("nan")))
    return dict(ratio_real=ratio_real, ratio_shuffled=ratio_shuffled, contrast=float(contrast), lo=lo, hi=hi,
                n_pieces=int(len(real)), n_pianists=int(G), passes=bool(lo > 0), n_shuffles=int(n_shuffles),
                n_boot=int(n_boot), n_boot_dropped=n_dropped, seed=int(seed))


# ---------------------------------------------------------------- onset groups and chords


def onset_groups(q, tol_ticks: int = 3) -> np.ndarray:
    """Group id per note (notes sorted by onset): a group starts at a note whose onset is more than
    ``tol_ticks`` after the current group's first onset."""
    on = np.asarray(q["onset"], dtype=np.int64)
    g = np.zeros(len(on), dtype=np.int64)
    if len(on) == 0:
        return g
    cur, first = 0, on[0]
    for i in range(1, len(on)):
        if on[i] - first > tol_ticks:
            cur += 1
            first = on[i]
        g[i] = cur
    return g


def _template_matrix():
    names, rows = [], []
    for qual, iv in CHORD_TEMPLATES.items():
        for root in range(12):
            v = np.zeros(12)
            v[[(root + i) % 12 for i in iv]] = 1.0
            names.append((root, qual))
            rows.append(v / np.linalg.norm(v))
    return names, np.array(rows)


_TEMPLATE_NAMES, _TEMPLATES = _template_matrix()


def estimate_chords(q, win_ms: int = 1000) -> list[tuple[float, int, str]]:
    """(window start s, root pc, quality) for each non-silent window of ``win_ms``: the template (7 qualities
    × 12 roots) with the highest cosine to the window's velocity-weighted chroma."""
    ch = chroma(q, win_ms)
    out = []
    for i, c in enumerate(ch):
        n = np.linalg.norm(c)
        if n == 0:
            continue
        root, qual = _TEMPLATE_NAMES[int(np.argmax(_TEMPLATES @ (c / n)))]
        out.append((i * win_ms / 1000.0, root, qual))
    return out


def chord_degree(pitch: int, root: int, quality: str) -> Literal["root", "third", "fifth", "seventh",
                                                                  "other_chord", "non_chord"]:
    """Role of ``pitch`` in the chord (root, quality)."""
    iv = (int(pitch) - int(root)) % 12
    tpl = CHORD_TEMPLATES[quality]
    if iv not in tpl:
        return "non_chord"
    k = tpl.index(iv)
    return _ROLES[k] if k < len(_ROLES) else "other_chord"


def chord_tone_ratio(q, chords) -> float:
    """Share of notes whose pitch class belongs to the chord of the window containing their onset
    (the last chord starting at or before the onset); nan for an empty clip or no chords."""
    if len(q) == 0 or not chords:
        return float("nan")
    starts = np.array([c[0] for c in chords])
    idx = np.searchsorted(starts, q["onset"].astype(np.float64) * TICK_MS / 1000.0, side="right") - 1
    hit = 0
    for p, i in zip(q["pitch"].tolist(), idx.tolist()):
        if i >= 0 and chord_degree(p, chords[i][1], chords[i][2]) != "non_chord":
            hit += 1
    return hit / len(q)


# ---------------------------------------------------------------- per-clip metrics


def _entropy_bits(counts) -> float:
    p = np.asarray(counts, dtype=np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum()) + 0.0


def pc_entropy(q, window_s: float) -> float:
    """Mean over non-empty, non-overlapping windows of the pitch-class entropy (bits) of the notes starting there."""
    if len(q) == 0:
        return float("nan")
    w = (q["onset"].astype(np.int64) * TICK_MS) // int(round(window_s * 1000))
    pc = q["pitch"].astype(np.int64) % 12
    ent = [_entropy_bits(np.bincount(pc[w == k], minlength=12)) for k in np.unique(w)]
    return float(np.mean(ent))


def repetition_rate(intervals, n: int = 4) -> float:
    """Share of interval n-grams that occur more than once in the sequence (nan if there is no n-gram)."""
    x = np.asarray(intervals).tolist()
    grams = [tuple(x[i:i + n]) for i in range(len(x) - n + 1)]
    if not grams:
        return float("nan")
    c = Counter(grams)
    return sum(c[g] > 1 for g in grams) / len(grams)


def _top_voice(q, groups) -> np.ndarray:
    top = np.full(groups.max() + 1 if len(groups) else 0, -1, dtype=np.int64)
    np.maximum.at(top, groups, q["pitch"].astype(np.int64))
    return top


def _polyphony(q) -> float:
    """Mean number of sounding notes over the ticks where at least one note sounds."""
    on = q["onset"].astype(np.int64)
    off = on + q["dur"].astype(np.int64)
    base = on.min()
    d = np.zeros(int(off.max() - base) + 1)
    np.add.at(d, on - base, 1.0)
    np.add.at(d, off - base, -1.0)
    act = np.cumsum(d)[:-1]
    return float(act[act > 0].mean()) if (act > 0).any() else float("nan")


def _pc_profile(q) -> np.ndarray:
    return np.bincount(q["pitch"].astype(np.int64) % 12,
                       weights=q["dur"].astype(np.float64) * q["vel"].astype(np.float64), minlength=12)


def clip_metrics(q, prompt_q=None) -> dict:
    """PLAN §8.4 metrics of one clip (QNOTE sorted by onset). Distributions (``log_ioi``, ``log_dur``,
    ``top_intervals``) are arrays; the rest are floats (nan when undefined).

    - notes_per_s over the clip's extent (first onset to last offset); polyphony = mean sounding notes over the
      non-silent ticks;
    - log_ioi: log seconds between consecutive onset groups (30 ms tolerance); log_dur: log seconds per note;
    - top_intervals: semitone steps of the top voice (highest pitch per onset group); repetition_4gram on them;
    - hcdf_peaks_per_s: HCDF peaks above the clip's 80th percentile per second;
    - tonal_consistency: cosine of the duration × velocity weighted pitch-class profiles of ``prompt_q`` and the
      clip (nan without a prompt).
    """
    nan = float("nan")
    empty = np.zeros(0)
    if len(q) == 0:
        return dict(notes_per_s=0.0, polyphony=nan, pitch_mean=nan, pitch_std=nan, pitch_range=nan,
                    pc_entropy_2s=nan, pc_entropy_8s=nan, log_ioi=empty, log_dur=empty, vel_mean=nan, vel_std=nan,
                    top_intervals=empty.astype(np.int64), repetition_4gram=nan, hcdf_peaks_per_s=nan,
                    tonal_consistency=nan)
    q = q[np.lexsort((q["pitch"], q["onset"]))]
    on = q["onset"].astype(np.int64)
    off = on + q["dur"].astype(np.int64)
    dur_s = (off.max() - on.min()) * TICK_MS / 1000.0
    pitch = q["pitch"].astype(np.float64)
    vel = q["vel"].astype(np.float64)
    g = onset_groups(q)
    g_on = on[np.r_[0, np.flatnonzero(np.diff(g)) + 1]]  # sorted by onset: a group's first note is its start
    top = _top_voice(q, g)
    top_iv = np.diff(top)
    peaks = harmonic_change_peaks(hcdf(q))
    tc = nan
    if prompt_q is not None and len(prompt_q):
        a, b = _pc_profile(prompt_q), _pc_profile(q)
        tc = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return dict(
        notes_per_s=len(q) / dur_s,
        polyphony=_polyphony(q),
        pitch_mean=float(pitch.mean()), pitch_std=float(pitch.std()), pitch_range=float(pitch.max() - pitch.min()),
        pc_entropy_2s=pc_entropy(q, 2.0), pc_entropy_8s=pc_entropy(q, 8.0),
        log_ioi=np.log(np.diff(g_on) * TICK_MS / 1000.0),
        log_dur=np.log(q["dur"].astype(np.float64) * TICK_MS / 1000.0),
        vel_mean=float(vel.mean()), vel_std=float(vel.std()),
        top_intervals=top_iv.astype(np.int64),
        repetition_4gram=repetition_rate(top_iv, 4),
        hcdf_peaks_per_s=len(peaks) / dur_s,
        tonal_consistency=tc,
    )


# ---------------------------------------------------------------- distribution comparisons


def overlap_area(x, y, n_grid: int = 2000) -> float:
    """Overlap area of the Gaussian KDEs (Scott bandwidth) of x and y on a common grid (nan if undefined)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) < 2 or len(y) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    kx, ky = gaussian_kde(x), gaussian_kde(y)
    pad = 5 * max(np.sqrt(kx.covariance[0, 0]), np.sqrt(ky.covariance[0, 0]))
    grid = np.linspace(min(x.min(), y.min()) - pad, max(x.max(), y.max()) + pad, n_grid)
    return float(np.trapezoid(np.minimum(kx(grid), ky(grid)), grid))


def wasserstein_norm(x, y_real) -> float:
    """1-Wasserstein distance between x and the real values, divided by the real values' std."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y_real, dtype=np.float64)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0 or y.std() == 0:
        return float("nan")
    return float(wasserstein_distance(x, y) / y.std())
