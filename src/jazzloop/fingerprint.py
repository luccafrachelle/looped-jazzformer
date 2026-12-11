"""Transcription-robust recording fingerprints (skyline pitch n-grams) and an inverted index.

Ported from notes/research/scripts_datos/fp.py, fp2.py and fp_calibrate2.py. The index is stored as
hash-sorted numpy arrays and queried with ``np.searchsorted``.
"""
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# "vote" and "threshold" are not arguments of grams(): pass n_gram and win_ms explicitly.
FP_MAIN = dict(n_gram=6, win_ms=50, vote=True, threshold=0.08)
FP_NOVOTE = dict(n_gram=8, win_ms=35, vote=False, threshold=0.10)

_MUL = np.uint64(0x100000001B3)
_MIX = np.uint64(0x9E3779B97F4A7C15)
_OFFSET = np.uint64(0xCBF29CE484222325)


def skyline(n, win_ms: int = 50):
    """Group notes whose onset is within ``win_ms`` of the group's first onset; keep the top pitch.

    Returns (times in s as float64, pitches as int16), one entry per group at the group's first onset.
    """
    if len(n) == 0:
        return np.empty(0, np.float64), np.empty(0, np.int16)
    on = np.sort(n["onset_ms"].astype(np.int64), kind="stable")
    order = np.argsort(n["onset_ms"], kind="stable")
    pit = n["pitch"][order].astype(np.int16)
    starts, i, m = [], 0, len(on)
    while i < m:
        starts.append(i)
        i = int(np.searchsorted(on, on[i] + win_ms, side="right"))
    starts = np.asarray(starts)
    return on[starts] / 1000.0, np.maximum.reduceat(pit, starts)


def grams(n, n_gram: int = 6, min_distinct: int = 3, win_ms: int = 50):
    """Hash of every run of ``n_gram`` consecutive skyline pitches with >= ``min_distinct`` distinct values.

    Returns (unique uint64 hashes, float32 first onset in s of each hash), sorted by hash.
    """
    t, p = skyline(n, win_ms)
    if len(p) < n_gram:
        return np.empty(0, np.uint64), np.empty(0, np.float32)
    w = sliding_window_view(p, n_gram)
    s = np.sort(w, axis=1)
    ok = (1 + (s[:, 1:] != s[:, :-1]).sum(axis=1)) >= min_distinct
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return np.empty(0, np.uint64), np.empty(0, np.float32)
    w = w[idx].astype(np.uint64)
    h = np.full(len(idx), _OFFSET, dtype=np.uint64)
    for k in range(n_gram):
        h = (h ^ (w[:, k] + np.uint64(1))) * _MUL
        h ^= h >> np.uint64(29)
        h *= _MIX
    uh, first = np.unique(h, return_index=True)  # first occurrence of each hash
    return uh, t[idx[first]].astype(np.float32)


class RefIndex:
    """Inverted index hash -> (reference, first onset), hashes sorted, df-filtered."""

    def __init__(self, hashes, ref_pos, times, ref_ids, ref_n, max_df):
        self.hashes, self.ref_pos, self.times = hashes, ref_pos, times
        self.ref_ids, self.ref_n, self.max_df = ref_ids, ref_n, int(max_df)

    @classmethod
    def build(cls, refs, max_df: int = 20) -> "RefIndex":
        """``refs``: iterable of (ref_id, hashes, first_onset_s) with unique hashes per ref."""
        ids, ns, hs, ps, ts = [], [], [], [], []
        for pos, (rid, h, t) in enumerate(refs):
            ids.append(rid)
            ns.append(len(h))
            hs.append(np.asarray(h, np.uint64))
            ts.append(np.asarray(t, np.float32))
            ps.append(np.full(len(h), pos, np.int32))
        cat = lambda a, dt: np.concatenate(a) if a else np.empty(0, dt)
        h, p, t = cat(hs, np.uint64), cat(ps, np.int32), cat(ts, np.float32)
        order = np.argsort(h, kind="stable")
        h, p, t = h[order], p[order], t[order]
        uh, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
        keep = cnt[inv] <= max_df
        return cls(h[keep], p[keep], t[keep], np.asarray(ids, np.int64), np.asarray(ns, np.int64), max_df)

    def query(self, hashes, t, vote: bool = True, bin_s: float = 1.0, min_score: float = 0.02):
        """Score every reference sharing hashes with the query; descending (ref_id, score) list."""
        hashes = np.asarray(hashes, np.uint64)
        if len(hashes) == 0 or len(self.hashes) == 0:
            return []
        lo = np.searchsorted(self.hashes, hashes, side="left")
        hi = np.searchsorted(self.hashes, hashes, side="right")
        cnt = hi - lo
        if cnt.sum() == 0:
            return []
        qi = np.repeat(np.arange(len(hashes)), cnt)
        ent = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
        pos = self.ref_pos[ent].astype(np.int64)
        if vote:
            b = np.rint((self.times[ent].astype(np.float64) - np.asarray(t, np.float64)[qi]) / bin_s).astype(np.int64)
            b -= b.min() - 1
            span = int(b.max()) + 2
            key, c = np.unique(pos * span + b, return_counts=True)
            tot = c.astype(np.int64)
            for d in (-1, 1):
                j = np.searchsorted(key, key + d)
                j = np.minimum(j, len(key) - 1)
                tot += np.where(key[j] == key + d, c[j], 0)
            best = np.zeros(len(self.ref_ids), np.int64)
            np.maximum.at(best, key // span, tot)
        else:
            best = np.bincount(pos, minlength=len(self.ref_ids))
        sc = best / np.maximum(1, np.minimum(len(hashes), self.ref_n))
        sel = np.flatnonzero((best > 0) & (sc >= min_score))
        sel = sel[np.argsort(-sc[sel], kind="stable")]
        return [(int(self.ref_ids[i]), float(sc[i])) for i in sel]

    def save(self, path) -> None:
        np.savez(path, hashes=self.hashes, ref_pos=self.ref_pos, times=self.times,
                 ref_ids=self.ref_ids, ref_n=self.ref_n, max_df=np.int64(self.max_df))

    @classmethod
    def load(cls, path) -> "RefIndex":
        with np.load(Path(path)) as z:
            return cls(z["hashes"], z["ref_pos"], z["times"], z["ref_ids"], z["ref_n"], z["max_df"])
