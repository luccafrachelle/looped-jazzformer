"""MidiTok TSD tokenizer at 10 ms resolution, plus lookup tables and a robust own decoder."""
from pathlib import Path

import miditok
import numpy as np
from miditok import TSD, TokenizerConfig

from .midi_io import to_score
from .notes import QNOTE_DTYPE

SPECIAL, TIME, PITCH, VEL, DUR = 0, 1, 2, 3, 4

TSD_KWARGS = dict(
    pitch_range=(21, 108),  # inclusive on both ends in miditok 3.1.1
    beat_res={(0, 4): 50, (4, 12): 10},  # tpq 50 at 120 BPM: 10 ms up to 2 s, 50 ms from 2 to 6 s
    num_velocities=25,
    special_tokens=["PAD", "BOS", "EOS"],
    use_velocities=True,
    use_time_signatures=False,
    use_tempos=False,
    use_sustain_pedals=False,
    use_chords=False,
    use_rests=False,
    use_programs=False,
    use_pitchdrum_tokens=False,
    remove_duplicated_notes=True,
    encode_ids_split="no",
)

MAX_DUR_TICKS = 600


def build_tokenizer() -> TSD:
    return TSD(TokenizerConfig(**TSD_KWARGS))


def _time_ticks(name: str) -> int:
    """'a.b.c' -> a*50 + b*(50/c) ticks (tpq 50, so one tick is 10 ms)."""
    a, b, c = (int(x) for x in name.split("_", 1)[1].split("."))
    return a * 50 + b * 50 // c


class Tok:
    def __init__(self, tsd: TSD):
        self.tsd = tsd
        self.vocab_size = len(tsd)
        v = tsd.vocab
        self.pad, self.bos, self.eos = v["PAD_None"], v["BOS_None"], v["EOS_None"]
        n = self.vocab_size
        self.type_of = np.zeros(n, dtype=np.int8)
        self.ticks_of = np.full(n, -1, dtype=np.int16)
        self.pitch_of = np.full(n, -1, dtype=np.int16)
        self.vel_of = np.full(n, -1, dtype=np.int16)
        for name, i in v.items():
            kind = name.split("_", 1)[0]
            if kind == "TimeShift":
                self.type_of[i], self.ticks_of[i] = TIME, _time_ticks(name)
            elif kind == "Duration":
                self.type_of[i], self.ticks_of[i] = DUR, _time_ticks(name)
            elif kind == "Pitch":
                self.type_of[i], self.pitch_of[i] = PITCH, int(name.split("_")[1])
            elif kind == "Velocity":
                self.type_of[i], self.vel_of[i] = VEL, int(name.split("_")[1])
        self._vel_bins = np.array(sorted(set(self.vel_of[self.type_of == VEL].tolist())), dtype=np.int32)
        self._dur_ids = {int(t): i for i, t in enumerate(self.ticks_of) if self.type_of[i] == DUR}
        self._pitch_ids = {int(p): i for i, p in enumerate(self.pitch_of) if self.type_of[i] == PITCH}
        self._vel_ids = {int(x): i for i, x in enumerate(self.vel_of) if self.type_of[i] == VEL}

    def snap(self, q) -> np.ndarray:
        """Move velocity to the nearest MidiTok bin and duration to the TSD grid."""
        out = np.array(q, dtype=QNOTE_DTYPE, copy=True)
        if len(out) == 0:
            return out
        v = out["vel"].astype(np.int32)
        out["vel"] = self._vel_bins[np.abs(v[:, None] - self._vel_bins[None, :]).argmin(axis=1)]
        d = out["dur"].astype(np.int64)
        d = np.where(d <= 200, d, np.rint(d / 5.0).astype(np.int64) * 5)
        out["dur"] = np.clip(d, 1, MAX_DUR_TICKS)
        return out

    def encode(self, q) -> np.ndarray:
        """Notes (already snapped) -> ids, without BOS/EOS."""
        if len(q) == 0:
            return np.empty(0, dtype=np.uint16)
        q = q[np.lexsort((q["pitch"], q["onset"]))]
        seq = self.tsd.encode(to_score(q))
        seq = seq[0] if isinstance(seq, list) else seq
        return np.asarray(seq.ids, dtype=np.uint16)

    def decode(self, ids) -> tuple[np.ndarray, int]:
        """ids -> (notes, number of grammar violations). Grammar: [TimeShift*] Pitch Velocity Duration.

        PAD/BOS/EOS are ignored. A misplaced token counts one violation and discards any
        incomplete note; a Pitch always starts a fresh note. Never raises.
        """
        notes, viol, _ = self._scan(ids, None)
        return notes, viol

    def decode_split(self, ids, seam: int) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Decode ids as one stream, split at token index ``seam`` (e.g. prompt | continuation).

        Returns (notes before, notes after, violations before, violations after). A note belongs to the side
        where its Duration token is (so a note straddling the seam goes after); onsets of the notes after are
        relative to the time cursor at the seam (clipped at 0). The trailing incomplete note of the first part is
        not a violation: the stream continues. Violations from ``seam`` onward count after.
        """
        notes, viol, (n_s, v_s, t_s) = self._scan(ids, seam)
        after = notes[n_s:].copy()
        after["onset"] = np.maximum(after["onset"].astype(np.int64) - t_s, 0)
        return notes[:n_s], after, v_s, viol - v_s

    def _scan(self, ids, seam: int | None) -> tuple[np.ndarray, int, tuple[int, int, int]]:
        notes, viol = [], 0
        t, pitch, vel = 0, None, None
        ids = np.asarray(ids).astype(np.int64).tolist()
        at_seam = (0, 0, 0)
        for j, i in enumerate(ids):
            if j == seam:
                at_seam = (len(notes), viol, t)
            if i < 0 or i >= self.vocab_size:
                viol += 1
                pitch = vel = None
                continue
            k = self.type_of[i]
            if k == SPECIAL:
                continue
            if k == TIME:
                if pitch is not None:
                    viol += 1
                    pitch = vel = None
                t += int(self.ticks_of[i])
            elif k == PITCH:
                if pitch is not None:
                    viol += 1
                pitch, vel = int(self.pitch_of[i]), None
            elif k == VEL:
                if pitch is None or vel is not None:
                    viol += 1
                    pitch = vel = None
                else:
                    vel = int(self.vel_of[i])
            else:  # DUR
                if pitch is None or vel is None:
                    viol += 1
                else:
                    notes.append((t, int(self.ticks_of[i]), pitch, vel))
                pitch = vel = None
        if seam is not None and seam >= len(ids):
            at_seam = (len(notes), viol, t)
        if pitch is not None:
            viol += 1
        return np.array(notes, dtype=QNOTE_DTYPE), viol, at_seam


def load_tok(path="data/tokenizer/tsd10ms.json") -> Tok:
    return Tok(TSD(params=str(path)))


def require_tok(path="data/tokenizer/tsd10ms.json") -> Tok:
    """``load_tok(path)``, or exit 1 with a message if the file is missing.

    Scripts never fall back to a freshly built tokenizer: a different vocabulary would silently corrupt results.
    """
    if not Path(path).is_file():
        raise SystemExit(f"tokenizer {path} not found: build it with scripts/build_tokenizer.py "
                         "or pass --tokenizer")
    return load_tok(path)
