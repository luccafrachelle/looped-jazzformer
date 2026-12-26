"""Note arrays: sustain-pedal folding, cleaning, quantization and augmentation."""
import numpy as np

NOTE_DTYPE = [("onset_ms", "<i4"), ("dur_ms", "<i4"), ("pitch", "u1"), ("vel", "u1")]
QNOTE_DTYPE = [("onset", "<i4"), ("dur", "<i4"), ("pitch", "u1"), ("vel", "u1")]

PITCH_MIN, PITCH_MAX = 21, 108


def pedal_intervals(times_s, values, t_end) -> np.ndarray:
    """Pedal-down intervals (seconds) as an array of shape (k, 2).

    A value >= 64 is down. Zero-length intervals are dropped; a press still open at the end
    is closed at ``t_end``.
    """
    times_s = np.asarray(times_s, dtype=np.float64)
    down_ev = np.asarray(values) >= 64
    order = np.argsort(times_s, kind="stable")
    out, down = [], None
    for t, d in zip(times_s[order], down_ev[order]):
        if d and down is None:
            down = float(t)
        elif not d and down is not None:
            if t > down:
                out.append((down, float(t)))
            down = None
    if down is not None and t_end > down:
        out.append((down, float(t_end)))
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def fold_sustain(n, intervals) -> np.ndarray:
    """Music Transformer sustain rule (vectorized port of ``fold`` in pedal_compare.py).

    An offset inside a pedal-down span moves to the pedal release, capped at the next onset of
    the same pitch; a note is never shortened. ``intervals`` are in seconds, ``n`` in ms.
    """
    out = n.copy()
    if len(n) == 0:
        return out
    on = n["onset_ms"].astype(np.float64)
    off = on + n["dur_ms"]
    f = off.copy()
    iv = np.asarray(intervals, dtype=np.float64).reshape(-1, 2) * 1000.0
    st, en = iv[:, 0], iv[:, 1]
    if len(st):
        i = np.searchsorted(st, off, side="right") - 1
        m = (i >= 0) & (off < en[np.maximum(i, 0)])
        f[m] = en[i[m]]
    order = np.lexsort((on, n["pitch"]))
    nxt = np.full(len(n), np.inf)
    same = n["pitch"][order][1:] == n["pitch"][order][:-1]
    nxt[order[:-1]] = np.where(same, on[order][1:], np.inf)
    cap = (f > nxt) & (nxt > on)
    f[cap] = np.maximum(nxt[cap], off[cap])
    out["dur_ms"] = np.rint(f - on).astype(np.int32)
    return out


def clean(n, window_s=None, max_dur_ms: int = 6000) -> np.ndarray:
    """Window trim, drop invalid notes, clip long durations, shift so the piece starts at 0."""
    n = n.copy()
    if window_s is not None:
        s, e = int(round(window_s[0] * 1000)), int(round(window_s[1] * 1000))
        n = n[(n["onset_ms"] >= s) & (n["onset_ms"] < e)]
        n["dur_ms"] = np.minimum(n["dur_ms"], e - n["onset_ms"])
    n = n[(n["dur_ms"] > 0) & (n["pitch"] >= PITCH_MIN) & (n["pitch"] <= PITCH_MAX)]
    n["dur_ms"] = np.minimum(n["dur_ms"], max_dur_ms)
    if len(n):
        n["onset_ms"] = n["onset_ms"] - n["onset_ms"].min()
    return n


def quantize(n) -> np.ndarray:
    """10 ms ticks; dedupe by (onset, pitch) keeping the longest; sorted by (onset, pitch)."""
    q = np.empty(len(n), dtype=QNOTE_DTYPE)
    q["onset"] = np.rint(n["onset_ms"] / 10.0)
    q["dur"] = np.maximum(1, np.rint(n["dur_ms"] / 10.0))
    q["pitch"], q["vel"] = n["pitch"], n["vel"]
    if len(q) == 0:
        return q
    q = q[np.lexsort((-q["dur"], q["pitch"], q["onset"]))]
    keep = np.ones(len(q), dtype=bool)
    keep[1:] = (q["onset"][1:] != q["onset"][:-1]) | (q["pitch"][1:] != q["pitch"][:-1])
    return q[keep]


def augment(n, semitones: int, alpha: float) -> np.ndarray:
    """Transpose (dropping notes outside [21, 108]) and scale time by ``alpha``."""
    p = n["pitch"].astype(np.int32) + semitones
    out = n[(p >= PITCH_MIN) & (p <= PITCH_MAX)].copy()
    out["pitch"] = p[(p >= PITCH_MIN) & (p <= PITCH_MAX)]
    out["onset_ms"] = np.rint(out["onset_ms"] * alpha)
    out["dur_ms"] = np.rint(out["dur_ms"] * alpha)
    return out
