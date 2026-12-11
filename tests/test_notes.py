import numpy as np
import pytest
import symusic

from conftest import make_midi_bytes
from fixtures.pedal_fold_ref import fold as ref_fold, pedal_intervals as ref_pedal_intervals
from jazzloop import midi_io, notes
from jazzloop.notes import NOTE_DTYPE, QNOTE_DTYPE

# tpq 500 at 120 BPM: 1 tick == 1 ms.
MS = dict(tpq=500, tempos=[(0, 120.0)])


def nd(rows):
    return np.array(rows, dtype=NOTE_DTYPE)


def qd(rows):
    return np.array(rows, dtype=QNOTE_DTYPE)


def read(notes_, cc64=None, fold=True):
    return midi_io.read_midi(make_midi_bytes(notes_, cc64=cc64, **MS), fold_pedal=fold)


def test_fold_extends_to_pedal_up():
    n = read([(0, 500, 60, 80)], cc64=[(200, 127), (1200, 0)])
    assert n["dur_ms"][0] == 1200


def test_fold_stops_at_same_pitch_reattack():
    n = read([(0, 300, 60, 80), (800, 200, 60, 80)], cc64=[(0, 127), (2000, 0)])
    assert list(n["onset_ms"] + n["dur_ms"]) == [800, 2000]


def test_fold_never_shortens():
    # Built as arrays: a MIDI file cannot carry overlapping same-pitch notes faithfully.
    n = nd([(0, 1000, 60, 80), (500, 200, 60, 80)])
    out = notes.fold_sustain(n, notes.pedal_intervals(np.array([0.8, 2.0]), np.array([127, 0]), 2.0))
    assert out["dur_ms"][0] == 1000


def test_fold_no_pedal_unchanged():
    raw = [(0, 300, 60, 80), (400, 250, 64, 70)]
    a = read(raw, fold=True)
    b = read(raw, fold=False)
    assert a.tobytes() == b.tobytes()
    assert list(a["dur_ms"]) == [300, 250]


def test_fold_open_pedal_closed_at_last_offset():
    iv = notes.pedal_intervals(np.array([1.0]), np.array([127]), 3.0)
    assert iv.shape == (1, 2) and iv[0].tolist() == [1.0, 3.0]
    n = read([(0, 1200, 60, 80), (1500, 500, 62, 80)], cc64=[(1000, 127)])
    assert list(n["onset_ms"] + n["dur_ms"]) == [2000, 2000]


def test_pedal_intervals_values_and_empty():
    iv = notes.pedal_intervals(np.array([0.0, 1.0, 1.0, 2.0, 3.0]), np.array([100, 0, 0, 64, 10]), 9.0)
    assert iv.tolist() == [[0.0, 1.0], [2.0, 3.0]]
    assert notes.pedal_intervals(np.array([]), np.array([]), 5.0).shape == (0, 2)


def test_fold_matches_reference():
    for seed in range(20):
        rng = np.random.default_rng(seed)
        k = int(rng.integers(20, 60))
        on = np.sort(rng.integers(0, 20000, k))
        du = rng.integers(20, 2500, k)
        pitch = rng.choice([60, 62, 64, 67], k)
        n = nd(list(zip(on, du, pitch, np.full(k, 80))))
        ev_t = np.sort(rng.uniform(0, 22.0, 2 * int(rng.integers(1, 8))))
        ev_v = np.tile([127, 0], len(ev_t) // 2)
        t_end = float((on + du).max()) / 1000.0
        iv = notes.pedal_intervals(ev_t, ev_v, t_end)
        out = notes.fold_sustain(n, iv)

        class _C:
            def __init__(s, t, v):
                s.time, s.value, s.number = t, v, 64

        class _T:
            controls = [_C(t, v) for t, v in zip(ev_t, ev_v)]

        class _S:
            tracks = [_T()]

        st, en = ref_pedal_intervals(_S(), t_end)
        ref = ref_fold(on / 1000.0, (on + du) / 1000.0, pitch, st, en)
        assert np.all(np.abs((out["onset_ms"] + out["dur_ms"]) - ref * 1000.0) <= 1.0), seed
        assert np.all(out["dur_ms"] >= du)


def test_read_midi_seconds():
    raw = [(0, 384, 60, 90, 0), (384, 192, 64, 80, 1), (768, 384, 67, 70, 1)]
    n = midi_io.read_midi(make_midi_bytes(raw, tpq=384, tempos=[(0, 120.0)]), fold_pedal=False)
    assert n.dtype == NOTE_DTYPE
    assert n["onset_ms"].tolist() == pytest.approx([0, 500, 1000], abs=1)
    assert n["dur_ms"].tolist() == pytest.approx([500, 250, 500], abs=1)
    assert n["pitch"].tolist() == [60, 64, 67]


def test_read_midi_tempo_change():
    raw = [(0, 100, 60, 80), (384, 100, 62, 80)]
    n = midi_io.read_midi(make_midi_bytes(raw, tpq=384, tempos=[(0, 60.0), (384, 120.0)]), fold_pedal=False)
    assert abs(int(n["onset_ms"][1]) - 1000) <= 1


def test_read_midi_skips_drums_and_accepts_path(tmp_path):
    sc = symusic.Score(480)
    a, d = symusic.Track(program=0), symusic.Track(program=0, is_drum=True)
    a.notes.append(symusic.Note(time=0, duration=100, pitch=60, velocity=80))
    d.notes.append(symusic.Note(time=0, duration=100, pitch=36, velocity=80))
    sc.tracks.extend([a, d])
    p = tmp_path / "x.mid"
    p.write_bytes(sc.dumps_midi())
    assert midi_io.read_midi(str(p))["pitch"].tolist() == [60]


def test_clean_trim_window():
    n = nd([(9900, 200, 60, 80), (10500, 200, 62, 80), (19500, 1500, 64, 80)])
    out = notes.clean(n, window_s=(10.0, 20.0))
    assert out["onset_ms"].tolist() == [0, 9000]
    assert out["dur_ms"].tolist() == [200, 500]
    assert out["pitch"].tolist() == [62, 64]


def test_clean_drops_zero_len_and_out_of_range():
    n = nd([(0, 0, 60, 80), (0, 100, 20, 80), (0, 100, 109, 80), (0, 100, 21, 80), (0, 100, 108, 80)])
    assert notes.clean(n)["pitch"].tolist() == [21, 108]


def test_clean_clips_long():
    assert notes.clean(nd([(0, 7000, 60, 80)]))["dur_ms"].tolist() == [6000]


def test_clean_empty_ok():
    out = notes.clean(nd([(100, 50, 60, 80)]), window_s=(10.0, 20.0))
    assert len(out) == 0 and out.dtype == NOTE_DTYPE
    assert len(notes.clean(nd([]))) == 0


def test_quantize_dedupe_sort():
    out = notes.quantize(nd([(3, 50, 60, 80), (4, 120, 60, 70)]))
    assert out.dtype == QNOTE_DTYPE and len(out) == 1
    assert out["onset"][0] == 0 and out["dur"][0] == 12
    two = notes.quantize(nd([(3, 50, 60, 80), (7, 50, 60, 80)]))
    assert two["onset"].tolist() == [0, 1]
    srt = notes.quantize(nd([(100, 3, 64, 80), (50, 3, 70, 80), (50, 3, 62, 80)]))
    assert srt["dur"].tolist() == [1, 1, 1]
    assert list(zip(srt["onset"], srt["pitch"])) == [(5, 62), (5, 70), (10, 64)]


def test_augment():
    n = nd([(1000, 500, 107, 80), (1000, 500, 60, 80)])
    out = notes.augment(n, 3, 1.1)
    assert out["pitch"].tolist() == [63]
    assert out["onset_ms"].tolist() == [1100] and out["dur_ms"].tolist() == [550]


def test_to_score_roundtrip(tmp_path):
    q = qd([(0, 30, 60, 64), (0, 12, 64, 64), (25, 100, 67, 64), (400, 1, 21, 64)])
    sc = midi_io.to_score(q)
    assert sc.ticks_per_quarter == 50
    back = notes.quantize(midi_io.read_midi(sc.dumps_midi(), fold_pedal=False))
    q_sorted = np.sort(q, order=["onset", "pitch"])
    assert back["onset"].tolist() == q_sorted["onset"].tolist()
    assert back["dur"].tolist() == q_sorted["dur"].tolist()
    assert back["pitch"].tolist() == q_sorted["pitch"].tolist()
    p = tmp_path / "o.mid"
    midi_io.write_midi(q, str(p))
    assert notes.quantize(midi_io.read_midi(str(p), fold_pedal=False))["dur"].tolist() == q_sorted["dur"].tolist()
