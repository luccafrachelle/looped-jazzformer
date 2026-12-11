"""MIDI <-> note arrays via symusic."""
import numpy as np
import symusic

from .notes import NOTE_DTYPE, fold_sustain, pedal_intervals


def read_midi(src, fold_pedal: bool = True) -> np.ndarray:
    """Read a MIDI path or bytes into NOTE_DTYPE (ms), merging all non-drum tracks.

    Tempo changes are honoured through symusic's second-based time. Only CC64 is used (when
    ``fold_pedal``); other CCs, tempos and time signatures are not returned.
    """
    score = symusic.Score.from_midi(src) if isinstance(src, (bytes, bytearray)) else symusic.Score(str(src))
    score = score.to("second")
    parts, ct, cv = [], [], []
    for tr in score.tracks:
        if tr.is_drum:
            continue
        a = tr.notes.numpy()
        start = a["time"].astype(np.float64)
        part = np.empty(len(start), dtype=NOTE_DTYPE)
        part["onset_ms"] = np.rint(start * 1000.0)
        part["dur_ms"] = np.rint((start + a["duration"]) * 1000.0) - part["onset_ms"]
        part["pitch"], part["vel"] = a["pitch"], a["velocity"]
        parts.append(part)
    for tr in score.tracks:
        c = tr.controls.numpy()
        m = c["number"] == 64
        ct.append(c["time"][m].astype(np.float64))
        cv.append(c["value"][m])
    n = np.concatenate(parts) if parts else np.empty(0, dtype=NOTE_DTYPE)
    n = n[np.lexsort((n["pitch"], n["onset_ms"]))]
    times = np.concatenate(ct) if ct else np.empty(0)
    if fold_pedal and len(times) and len(n):
        t_end = float((n["onset_ms"] + n["dur_ms"]).max()) / 1000.0
        n = fold_sustain(n, pedal_intervals(times, np.concatenate(cv), t_end))
    return n


def to_score(q) -> symusic.Score:
    """QNOTE -> Score with tpq 50 and 120 BPM, so one tick is 10 ms; a single piano track."""
    sc = symusic.Score(50)
    sc.tempos.append(symusic.Tempo(time=0, mspq=500000))
    tr = symusic.Track(program=0)
    for o, d, p, v in zip(q["onset"].tolist(), q["dur"].tolist(), q["pitch"].tolist(), q["vel"].tolist()):
        tr.notes.append(symusic.Note(time=o, duration=d, pitch=p, velocity=v))
    sc.tracks.append(tr)
    return sc


def write_midi(q, path) -> None:
    to_score(q).dump_midi(str(path))
