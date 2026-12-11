"""Trivial floors (PLAN 8.1): a unigram by token type and an interpolated Kneser-Ney 4-gram.

Both are fitted on whole pieces and score the targets 1..L-1 of a piece from its own history only, the same
targets ``evaluate_pieces`` scores: ``.bits(ids)`` has length ``len(ids) - 1``. ``.dist(history)`` is the full
next-token distribution after ``history`` (used to check normalization).
"""
from collections.abc import Iterable

import numpy as np

N_TYPES = 5


class UnigramByType:
    """p(v | prev) = P(type(v) | type(prev)) * P(v | type(v)), both add-one smoothed.

    The type chain carries the TSD grammar (Pitch -> Velocity -> Duration -> TimeShift/Pitch); within a type,
    tokens follow their unigram frequency.
    """

    def __init__(self, type_of: np.ndarray):
        self.type_of = np.asarray(type_of, dtype=np.int64)
        self.V = len(self.type_of)

    def fit(self, ids_iter: Iterable) -> "UnigramByType":
        tok_counts = np.zeros(self.V, dtype=np.float64)
        trans = np.zeros((N_TYPES, N_TYPES), dtype=np.float64)
        for x in ids_iter:
            x = np.asarray(x, dtype=np.int64)
            tok_counts += np.bincount(x, minlength=self.V)
            if len(x) >= 2:
                ty = self.type_of[x]
                np.add.at(trans, (ty[:-1], ty[1:]), 1.0)
        c = tok_counts + 1.0
        type_tot = np.bincount(self.type_of, weights=c, minlength=N_TYPES)
        self.p_in_type = c / type_tot[self.type_of]
        t = trans + 1.0
        self.p_type = t / t.sum(axis=1, keepdims=True)
        return self

    def dist(self, history) -> np.ndarray:
        prev = int(self.type_of[int(np.asarray(history)[-1])])
        return self.p_type[prev, self.type_of] * self.p_in_type

    def bits(self, ids) -> np.ndarray:
        x = np.asarray(ids, dtype=np.int64)
        if len(x) < 2:
            return np.empty(0, dtype=np.float64)
        p = self.p_type[self.type_of[x[:-1]], self.type_of[x[1:]]] * self.p_in_type[x[1:]]
        return -np.log2(p)


def _lookup(keys: np.ndarray, vals: np.ndarray, q: np.ndarray) -> np.ndarray:
    """vals[keys == q] for sorted unique ``keys``; 0 where q is absent."""
    if len(keys) == 0:
        return np.zeros(len(q), dtype=vals.dtype)
    i = np.minimum(np.searchsorted(keys, q), len(keys) - 1)
    return np.where(keys[i] == q, vals[i], 0).astype(vals.dtype)


class _Table:
    """Counts of k-grams (``keys`` int64 codes, ``cnt``) plus, per (k-1)-gram context, the total count and the
    number of distinct continuations."""

    def __init__(self, keys: np.ndarray, cnt: np.ndarray, base: int):
        self.keys, self.cnt = keys, cnt.astype(np.float64)
        ctx, inv = np.unique(keys // base, return_inverse=True)
        self.ctx = ctx
        self.ctx_tot = np.bincount(inv, weights=self.cnt)
        self.ctx_types = np.bincount(inv).astype(np.float64)


class KneserNey4:
    """Interpolated Kneser-Ney, orders 1-4, a single discount D; the order-1 model interpolates with uniform.

    The highest order a query uses (4, or less at the start of a piece) takes raw counts; lower orders take
    continuation counts N1+(. g). n-grams are coded as int64 in base V and counted with ``np.unique``.
    """

    ORDER = 4

    def __init__(self, vocab_size: int, d: float = 0.75):
        self.V, self.D = int(vocab_size), float(d)
        if self.V ** self.ORDER >= 2 ** 63:
            raise ValueError("vocabulary too large for int64 4-gram codes")

    def _codes(self, x: np.ndarray, k: int) -> np.ndarray:
        n = len(x) - k + 1
        c = np.zeros(max(n, 0), dtype=np.int64)
        for j in range(k):
            c = c * self.V + x[j:j + n]
        return c

    def fit(self, ids_iter: Iterable) -> "KneserNey4":
        grams = {k: [] for k in range(1, self.ORDER + 1)}
        for x in ids_iter:
            x = np.asarray(x, dtype=np.int64)
            for k in grams:
                if len(x) >= k:
                    grams[k].append(self._codes(x, k))
        self.raw, self.cont = {}, {}
        for k in range(1, self.ORDER + 1):
            allk = np.concatenate(grams[k]) if grams[k] else np.empty(0, dtype=np.int64)
            keys, cnt = np.unique(allk, return_counts=True)
            if k >= 2:
                self.raw[k] = _Table(keys, cnt, self.V)
            if k >= 2:  # continuation counts of the (k-1)-grams: distinct left extensions
                ckeys, ccnt = np.unique(keys % self.V ** (k - 1), return_counts=True)
                self.cont[k - 1] = _Table(ckeys, ccnt, self.V)
        return self

    def _prob(self, hist: np.ndarray, hlen: np.ndarray, w: np.ndarray) -> np.ndarray:
        """p(w | history) for rows of ``hist`` (N, 3), whose last ``hlen`` columns hold the history (<= 3)."""
        D, V = self.D, self.V
        t1 = self.cont[1]
        c1 = _lookup(t1.keys, t1.cnt, w)
        tot1 = t1.cnt.sum()
        p = np.maximum(c1 - D, 0.0) / tot1 + D * len(t1.keys) / tot1 / V
        for k in range(2, self.ORDER + 1):
            ok = hlen >= k - 1
            if not ok.any():
                break
            h = np.zeros(len(w), dtype=np.int64)
            for j in range(k - 1):  # context = last k-1 history tokens
                h = h * V + np.maximum(hist[:, 3 - (k - 1) + j], 0)
            top = hlen == k - 1
            tab_raw = self.raw[k]
            tab_cont = self.cont.get(k)
            new = p.copy()
            for tab, sel in ((tab_raw, ok & (top | (tab_cont is None))), (tab_cont, ok & ~top)):
                if tab is None or not sel.any():
                    continue
                hs, ws = h[sel], w[sel]
                tot = _lookup(tab.ctx, tab.ctx_tot, hs)
                types = _lookup(tab.ctx, tab.ctx_types, hs)
                c = _lookup(tab.keys, tab.cnt, hs * V + ws)
                seen = tot > 0
                q = p[sel]
                safe = np.where(seen, tot, 1.0)
                new[sel] = np.where(seen, (np.maximum(c - D, 0.0) + D * types * q) / safe, q)
            p = new
        return p

    def _hist(self, history, n: int) -> tuple[np.ndarray, np.ndarray]:
        h = np.asarray(history, dtype=np.int64)[-(self.ORDER - 1):]
        row = np.full(self.ORDER - 1, -1, dtype=np.int64)
        if len(h):
            row[-len(h):] = h
        return np.tile(row, (n, 1)), np.full(n, len(h), dtype=np.int64)

    def dist(self, history) -> np.ndarray:
        hist, hlen = self._hist(history, self.V)
        return self._prob(hist, hlen, np.arange(self.V, dtype=np.int64))

    def bits(self, ids) -> np.ndarray:
        x = np.asarray(ids, dtype=np.int64)
        n = len(x) - 1
        if n < 1:
            return np.empty(0, dtype=np.float64)
        t = np.arange(1, len(x))
        hist = np.full((n, self.ORDER - 1), -1, dtype=np.int64)
        for j in range(1, self.ORDER):  # column 3 - j holds x[t - j]
            hist[:, self.ORDER - 1 - j] = np.where(t - j >= 0, x[np.maximum(t - j, 0)], -1)
        hlen = np.minimum(t, self.ORDER - 1)
        return -np.log2(self._prob(hist, hlen, x[1:]))
