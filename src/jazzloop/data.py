"""Training/eval data pipeline: PRE token stream, jazz windows with on-the-fly augmentation, eval windows."""
import itertools
import math
from collections.abc import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .corpus import NoteStore, TokenStore
from .notes import augment as augment_notes
from .notes import quantize
from .tokenizer import Tok

STEP_WINDOWS = 64  # micro_bs * accum at the default settings: windows consumed per optimizer step
NOTES_PER_WINDOW = 800
INTERIOR_TAIL = 560  # interior windows start in [0, max(0, n - 560)]


class PretrainStream:
    """Pieces of ``mask`` permuted with ``default_rng(seed)``, concatenated into a virtual token stream.

    Windows hold ``seq_len + 1`` tokens with stride ``seq_len`` (so every stream position 1..n_windows*seq_len is
    a target exactly once); their order is permuted with ``default_rng(seed + 1)``.
    """

    def __init__(self, store: TokenStore, mask: np.ndarray, seq_len: int = 2048, seed: int = 1234):
        self.store, self.seq_len = store, seq_len
        pool = np.flatnonzero(np.asarray(mask, dtype=bool))
        self.pieces = pool[np.random.default_rng(seed).permutation(len(pool))]
        self.cum = np.zeros(len(pool) + 1, dtype=np.int64)
        self.cum[1:] = np.cumsum(store.lengths[self.pieces])
        self.total = int(self.cum[-1])
        self.n_windows = max(0, (self.total - 1) // seq_len)
        self.order = np.random.default_rng(seed + 1).permutation(self.n_windows)

    def window(self, k: int) -> np.ndarray:
        start = int(self.order[k % self.n_windows]) * self.seq_len
        pos = np.arange(start, start + self.seq_len + 1, dtype=np.int64)
        pi = np.searchsorted(self.cum, pos, side="right") - 1
        rows = self.store.offsets[self.pieces[pi]] + (pos - self.cum[pi])
        return np.asarray(self.store.tokens[rows]).astype(np.int64)


def step_batches(stream: PretrainStream, start_step: int, micro_bs: int = 8, accum: int = 8) -> Iterator[list]:
    """Infinite iterator of optimizer steps; step s uses windows [s*64, (s+1)*64) (wrapping), as ``accum``
    LongTensors of shape (micro_bs, seq_len + 1)."""
    per_step = micro_bs * accum
    for s in itertools.count(start_step):
        base = s * per_step
        yield [torch.from_numpy(np.stack([stream.window(base + a * micro_bs + b) for b in range(micro_bs)]))
               for a in range(accum)]


def steps_per_epoch(n_tokens: int, seq_len: int = 2048, windows_per_step: int = STEP_WINDOWS) -> int:
    return math.ceil(n_tokens / (windows_per_step * seq_len))


class JazzWindows(Dataset):
    """Windows sampled by index from a NoteStore: ``__getitem__(j)`` draws everything from ``default_rng([seed, j])``.

    Returns (ids int64 (seq_len + 1,), loss_mask bool (seq_len,)); PAD positions are masked out. BOS iff the
    window starts at note 0, EOS iff it reaches the end of the piece (PLAN 5.4). Pieces with < 2 notes are
    excluded. ``piece_ids`` (row positions) restricts ``store.ids(split)`` to a subset (others raise ValueError); with ``augment=False`` there is no
    transposition or stretch.
    """

    def __init__(self, store: NoteStore, tok: Tok, split: str = "train", seq_len: int = 2048, augment: bool = True,
                 seed: int = 0, p_start: float = 0.05, p_end: float = 0.05,
                 piece_ids: Sequence[int] | None = None):
        self.store, self.tok, self.seq_len, self.augment, self.seed = store, tok, seq_len, augment, seed
        self.p_start, self.p_end = p_start, p_end
        allowed = store.ids(split)  # always: this is what runs the test-split guard
        if piece_ids is None:
            ids = allowed
        else:
            ids = np.asarray(piece_ids, dtype=np.int64)
            if not np.isin(ids, allowed).all():
                raise ValueError(f"piece_ids must all belong to split {split!r}")
        n = (store.offsets[ids + 1] - store.offsets[ids]) if len(ids) else np.zeros(0, dtype=np.int64)
        self.pieces = ids[n >= 2]
        if len(self.pieces) == 0:
            raise ValueError("no pieces with >= 2 notes to sample windows from")
        self.n_notes = n[n >= 2]
        self.cum_notes = np.cumsum(self.n_notes)

    def __len__(self) -> int:
        return 2 ** 40  # sampling is by index; there are no real epochs

    def __getitem__(self, j: int):
        ids, mask, _ = self.sample(j)
        return ids, mask

    def sample(self, j: int):
        """(ids, loss_mask, info) with info = dict(piece, type in {start, end, interior}, k0)."""
        rng = np.random.default_rng([self.seed, int(j)])
        piece = int(self.pieces[np.searchsorted(self.cum_notes, rng.random() * self.cum_notes[-1], side="right")])
        u = rng.random()
        kind = "start" if u < self.p_start else "end" if u < self.p_start + self.p_end else "interior"
        shift, alpha = int(rng.integers(-5, 6)), float(np.exp(rng.uniform(np.log(0.9), np.log(1.1))))
        notes = self.store.get(piece)
        n = len(notes)
        k0 = int(rng.integers(0, max(0, n - INTERIOR_TAIL) + 1))  # always drawn, so the stream of draws is fixed
        if kind == "start":
            k0 = 0
        elif kind == "end":
            k0 = max(0, n - NOTES_PER_WINDOW)
        k1 = min(n, k0 + NOTES_PER_WINDOW)
        w = notes[k0:k1]
        if self.augment:
            a = augment_notes(w, shift, alpha)
            w = a if len(a) else augment_notes(w, 0, alpha)
        w = w.copy()
        w["onset_ms"] -= w["onset_ms"].min()
        tok = self.tok
        body = tok.encode(tok.snap(quantize(w))).astype(np.int64)
        seq = np.concatenate([[tok.bos] if k0 == 0 else [], body, [tok.eos] if k1 == n else []]).astype(np.int64)
        L = self.seq_len + 1
        seq = seq[-L:] if kind == "end" else seq[:L]
        ids = np.full(L, tok.pad, dtype=np.int64)
        ids[:len(seq)] = seq
        return ids, ids[1:] != tok.pad, dict(piece=piece, type=kind, k0=k0)


class _FromIndex(Sampler):
    def __init__(self, start: int):
        self.start = start

    def __iter__(self):
        return itertools.count(self.start)


def jazz_step_batches(ds: JazzWindows, start_step: int, micro_bs: int = 8, accum: int = 8,
                      workers: int = 8) -> Iterator[list]:
    """Infinite iterator; step s uses global indices [s*64, (s+1)*64) as ``accum`` (LongTensor, BoolTensor)
    micro-batches. The result does not depend on ``workers``.

    The loader iterator is built eagerly, here and not at the first ``next()``: building it draws a base seed
    from torch's CPU RNG, and the training loop restores its RNG state after calling this function.
    Workers start with ``forkserver``, never ``fork``: the trainer is multi-threaded (GPU poller, CUDA, compile
    workers) and a forked child can deadlock on a lock held by another thread. The dataset reaches them by pickle
    (the NoteStore memmap is reopened by path).
    """
    dl = DataLoader(ds, batch_size=micro_bs, sampler=_FromIndex(start_step * micro_bs * accum),
                    num_workers=workers, prefetch_factor=2 if workers else None,
                    multiprocessing_context="forkserver" if workers else None)
    it = iter(dl)

    def steps():
        while True:
            yield [next(it) for _ in range(accum)]
    return steps()


def eval_windows(ids: np.ndarray, seq_len: int = 2048, stride: int = 1024) -> list[tuple[np.ndarray, int]]:
    """Sliding windows of up to seq_len + 1 tokens, step ``stride``: (window, s) where targets window[s:] are scored.

    The first window scores every target (s = 1); later ones only the last ``stride`` targets, so each position
    1..len-1 is scored exactly once.
    """
    ids, out, done = np.asarray(ids), [], 0  # done: last absolute position already scored
    if len(ids) < 2:
        return out
    a = 0
    while done < len(ids) - 1:
        w = ids[a:a + seq_len + 1]
        out.append((w, done - a + 1))
        done = a + len(w) - 1
        a += stride
    return out


def collate_eval(windows, pad: int, seq_len: int = 2048) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(ids (B, seq_len+1) padded with ``pad``, score_from (B,), score_mask (B, seq_len)): target t is ids[:, t+1]
    and is scored iff score_from <= t+1 < window length."""
    B = len(windows)
    ids = np.full((B, seq_len + 1), pad, dtype=np.int64)
    start = np.zeros(B, dtype=np.int64)
    mask = np.zeros((B, seq_len), dtype=bool)
    for b, (w, s) in enumerate(windows):
        ids[b, :len(w)] = w
        start[b] = s
        mask[b, s - 1:len(w) - 1] = True
    return torch.from_numpy(ids), torch.from_numpy(start), torch.from_numpy(mask)


def fixed_subset(store: TokenStore, split: str, n_tokens: int, seed: int = 0) -> np.ndarray:
    """Row positions of ``split`` pieces, in ``default_rng(seed)`` order, until >= n_tokens tokens are gathered."""
    ids = store.ids(split)
    ids = ids[np.random.default_rng(seed).permutation(len(ids))]
    cum = np.cumsum(store.lengths[ids])
    k = int(np.searchsorted(cum, n_tokens, side="left")) + 1
    return ids[:k]
