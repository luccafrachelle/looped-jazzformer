"""On-disk stores for note arrays (NoteStore) and token ids (TokenStore), with the test guard in ``.ids()``.

Both stores keep a ``pieces.parquet`` sidecar whose row order is the store order: ``.ids()`` returns row
positions. A NoteStore and the TokenStore of the same source are written in one loop and share row order.
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .guard import check_test_access
from .midi_io import read_midi
from .notes import NOTE_DTYPE, PITCH_MAX, PITCH_MIN, clean

MIN_FREE_GB = 10.0
KNOWN_SPLITS = frozenset({"all", "train", "val", "test", "test_title_disjoint", "jtd_eval",
                          "heldout", "heldout_leak", "heldout_dup", "aria_val", "aria_test"})


def ensure_free_space(path, min_free_gb: float = MIN_FREE_GB, need_bytes: int = 0) -> None:
    """Abort (SystemExit) if the filesystem holding ``path`` has < ``min_free_gb`` GB free after ``need_bytes``."""
    p = Path(path)
    while not p.exists():
        p = p.parent
    free = shutil.disk_usage(p).free - need_bytes
    if free < min_free_gb * 1e9:
        raise SystemExit(f"not enough disk space at {p}: {free / 1e9:.1f} GB left, need >= {min_free_gb} GB")


def first_kept_onset_ms(n, window_s=None, max_dur_ms: int = 6000):
    """Original-time onset (ms) of the first note ``clean(n, window_s)`` keeps, i.e. the shift it subtracts.

    Mirrors the filters of ``notes.clean``; None if it keeps nothing.
    """
    on, du = n["onset_ms"].astype(np.int64), n["dur_ms"].astype(np.int64)
    keep = np.ones(len(n), dtype=bool)
    if window_s is not None:
        s, e = int(round(window_s[0] * 1000)), int(round(window_s[1] * 1000))
        keep = (on >= s) & (on < e)
        du = np.minimum(du, e - on)
    keep &= (du > 0) & (n["pitch"] >= PITCH_MIN) & (n["pitch"] <= PITCH_MAX)
    return int(on[keep].min()) if keep.any() else None


def clean_piece(data: bytes, window_s=None) -> dict:
    """Worker for the jazz corpora: MIDI bytes -> pedal-folded, cleaned notes (ms) and ``t0_s``.

    ``t0_s`` is the original-time onset that ``clean`` subtracted (P8). Errors are returned, not raised.
    """
    try:
        raw = read_midi(data, fold_pedal=True)
        t0 = first_kept_onset_ms(raw, window_s)
        return dict(notes=clean(raw, window_s), t0_s=None if t0 is None else t0 / 1000.0)
    except Exception as e:  # untrusted input: report and move on
        return dict(error=repr(e))


class _Store:
    def __init__(self, d):
        self.dir = Path(d)
        self.pieces = pd.read_parquet(self.dir / "pieces.parquet")

    def __len__(self) -> int:
        return len(self.pieces)

    def ids(self, split: str, model_free: bool = False) -> np.ndarray:
        """Row positions of ``split``. Test splits need the preregistration; "all" needs ``model_free=True``."""
        if split not in KNOWN_SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {sorted(KNOWN_SPLITS)}")
        check_test_access(split)
        p = self.pieces
        if split == "all":
            if not model_free:
                raise PermissionError('ids("all") includes test pieces: only model-free scripts may pass model_free=True')
            mask = np.ones(len(p), dtype=bool)
        elif split == "test_title_disjoint":
            mask = (p["split"] == "test").to_numpy() & ~p["has_title_in_train"].astype(bool).to_numpy()
        elif split == "jtd_eval":
            mask = p["jtd_eval"].astype(bool).to_numpy()
        else:
            mask = (p["split"] == split).to_numpy()
        return np.flatnonzero(mask)


class NoteStore(_Store):
    """Cleaned notes in ms (NOTE_DTYPE): notes.npy (concatenated), note_offsets.npy (int64, n + 1), pieces.parquet."""

    def __init__(self, d):
        super().__init__(d)
        self.offsets = np.load(self.dir / "note_offsets.npy")
        self.notes = np.load(self.dir / "notes.npy", mmap_mode="r")

    def __getstate__(self):
        """Pickled without the notes (DataLoader workers): the memmap is reopened from ``dir``, not copied."""
        return {k: v for k, v in self.__dict__.items() if k != "notes"}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.notes = np.load(self.dir / "notes.npy", mmap_mode="r")

    @staticmethod
    def write(d, pieces: pd.DataFrame, notes) -> None:
        if len(pieces) != len(notes):
            raise ValueError(f"{len(pieces)} pieces but {len(notes)} note arrays")
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        arrs = [np.asarray(n, dtype=NOTE_DTYPE) for n in notes]
        off = np.zeros(len(arrs) + 1, dtype=np.int64)
        off[1:] = np.cumsum([len(a) for a in arrs])
        np.save(d / "notes.npy", np.concatenate(arrs) if arrs else np.empty(0, dtype=NOTE_DTYPE))
        np.save(d / "note_offsets.npy", off)
        pieces.reset_index(drop=True).to_parquet(d / "pieces.parquet", index=False)

    def get(self, i: int) -> np.ndarray:
        return np.array(self.notes[self.offsets[i]:self.offsets[i + 1]])


class TokenStore(_Store):
    """Token ids: tokens.bin (flat uint16), offsets.npy (int64, n + 1), pieces.parquet."""

    def __init__(self, d):
        super().__init__(d)
        self.offsets = np.load(self.dir / "offsets.npy")
        self.lengths = np.diff(self.offsets)
        self.n_tokens = int(self.offsets[-1])
        self.tokens = (np.memmap(self.dir / "tokens.bin", dtype=np.uint16, mode="r")
                       if self.n_tokens else np.empty(0, np.uint16))

    @staticmethod
    def write(d, ids, pieces: pd.DataFrame) -> None:
        if len(pieces) != len(ids):
            raise ValueError(f"{len(pieces)} pieces but {len(ids)} token arrays")
        w = TokenStore.append_writer(d)
        for x in ids:
            w.add(x, None)
        w.close(pieces)

    @staticmethod
    def append_writer(d) -> "Writer":
        return Writer(d)

    def get(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i]:self.offsets[i + 1]]


class Writer:
    """Streams token arrays to tokens.bin; offsets.npy and pieces.parquet are written on ``close()``.

    A store whose writer was never closed has no offsets.npy and cannot be opened.
    """

    def __init__(self, d):
        self.dir = Path(d)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "offsets.npy").unlink(missing_ok=True)
        self._f = open(self.dir / "tokens.bin", "wb")
        self._off = [0]
        self._rows = []

    def add(self, ids, row) -> None:
        a = np.asarray(ids)
        if a.size and (a.min() < 0 or a.max() > np.iinfo(np.uint16).max):
            raise ValueError("token id out of uint16 range")
        self._f.write(a.astype(np.uint16).tobytes())
        self._off.append(self._off[-1] + int(a.size))
        self._rows.append(row)

    def close(self, pieces: pd.DataFrame | None = None) -> None:
        self._f.close()
        n = len(self._off) - 1
        if pieces is None:
            pieces = pd.DataFrame(self._rows)
        elif len(pieces) != n:
            raise ValueError(f"{len(pieces)} pieces rows but {n} token arrays were added")
        pieces.reset_index(drop=True).to_parquet(self.dir / "pieces.parquet", index=False)
        np.save(self.dir / "offsets.npy", np.asarray(self._off, dtype=np.int64))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            self._f.close()
