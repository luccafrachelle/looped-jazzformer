import json
from pathlib import Path

import numpy as np

from jazzloop.notes import QNOTE_DTYPE
from jazzloop.tokenizer import DUR, PITCH, TIME, VEL, build_tokenizer, load_tok

ROOT = Path(__file__).resolve().parents[1]


def _sorted(n):
    return n[np.lexsort((n["pitch"], n["onset"]))]


def _q(rows):
    return np.array(rows, dtype=QNOTE_DTYPE)


def quantize_dedupe(q):
    _, i = np.unique(q[["onset", "pitch"]], return_index=True)
    return q[np.sort(i)]


def _random_piece(rng, max_gap=1500):
    rows, t = [], 0
    for _ in range(int(rng.integers(1, 25))):
        t += int(rng.choice([0, 0, rng.integers(1, 60), rng.integers(1, max_gap)]))
        for p in rng.choice(np.arange(21, 109), size=int(rng.integers(1, 4)), replace=False):
            rows.append((t, int(rng.integers(1, 601)), int(p), int(rng.integers(1, 128))))
    return quantize_dedupe(np.array(rows, dtype=QNOTE_DTYPE))


def test_vocab_layout(tok):
    assert tok.vocab_size == 676
    assert (tok.pad, tok.bos, tok.eos) == (0, 1, 2)
    t = tok.type_of
    assert t.dtype == np.int8 and len(t) == 676
    for lo, hi, kind in [(3, 90, PITCH), (91, 115, VEL), (116, 395, DUR), (396, 675, TIME)]:
        assert (t[lo : hi + 1] == kind).all()
    assert (t[:3] == 0).all()
    assert tok.pitch_of[3] == 21 and tok.pitch_of[90] == 108


def test_time_values(tok):
    v = tok.tsd.vocab
    assert tok.ticks_of[v["TimeShift_0.1.50"]] == 1
    assert tok.ticks_of[v["TimeShift_4.0.10"]] == 200
    assert tok.ticks_of[v["TimeShift_4.1.10"]] == 205
    assert tok.ticks_of[116:396].max() == 600
    assert tok.ticks_of[396:676].max() == 600
    assert tok.ticks_of[:116].max() == -1


def test_long_silence(tok):
    q = _q([(0, 10, 60, 64), (1400, 10, 60, 64)])
    ids = tok.encode(tok.snap(q))
    shifts = tok.ticks_of[ids][tok.type_of[ids] == TIME]
    assert shifts.sum() == 1400
    assert sorted(shifts.tolist()) == [200, 600, 600]


def test_roundtrip_exact_random(tok):
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = _sorted(tok.snap(_random_piece(rng)))
        out, viol = tok.decode(tok.encode(s))
        assert viol == 0
        assert len(out) == len(s) and (_sorted(out) == s).all()


def test_decoder_matches_miditok(tok):
    rng = np.random.default_rng(1)
    for _ in range(50):
        # no same-pitch overlaps, so miditok's pairing is unambiguous
        rows, t = [], 0
        for _ in range(int(rng.integers(1, 15))):
            t += int(rng.integers(1, 300))
            rows.append((t, int(rng.integers(1, 50)), int(rng.integers(21, 109)), int(rng.integers(1, 128))))
        s = _sorted(tok.snap(_q(rows)))
        ids = tok.encode(s)
        mine, viol = tok.decode(ids)
        assert viol == 0
        theirs = tok.tsd.decode([ids.astype(int).tolist()])
        a = theirs.tracks[0].notes.numpy()
        ref = np.empty(len(a["time"]), dtype=QNOTE_DTYPE)
        ref["onset"], ref["dur"] = a["time"], a["duration"]
        ref["pitch"], ref["vel"] = a["pitch"], a["velocity"]
        ref = _sorted(ref)
        assert len(ref) == len(mine) and (_sorted(mine) == ref).all()


def test_grammar_violations(tok):
    v = tok.tsd.vocab
    P, V, D = v["Pitch_60"], v["Velocity_65"] if "Velocity_65" in v else v["Velocity_66"], v["Duration_0.5.50"]
    T = v["TimeShift_0.5.50"]
    n, k = tok.decode([P, P, V, D])
    assert k == 1 and len(n) == 1
    n, k = tok.decode([D, P, V, D])
    assert k == 1 and len(n) == 1
    n, k = tok.decode([T, P, V, D, T, P, V])
    assert k == 1 and len(n) == 1 and n["onset"][0] == 5
    n, k = tok.decode([tok.bos, P, V, D, tok.eos, tok.pad])
    assert k == 0 and len(n) == 1
    for junk in ([], [V], [T], [P, T, V, D], [999999, -1], [V, V, D, D, P]):
        tok.decode(junk)


def test_encode_order_invariant(tok):
    rng = np.random.default_rng(2)
    s = _sorted(tok.snap(_random_piece(rng)))
    ref = tok.encode(s)
    for _ in range(5):
        assert (tok.encode(s[rng.permutation(len(s))]) == ref).all()


def test_saved_matches_research_artifact(tmp_path):
    p = tmp_path / "t.json"
    build_tokenizer().save(p)
    mine = json.loads(p.read_text())["config"]
    ref = json.loads((ROOT / "notes/research/artefactos/tsd10ms_recommended.json").read_text())["config"]
    for k in ["pitch_range", "beat_res", "num_velocities", "special_tokens", "use_velocities", "use_chords",
              "use_rests", "use_tempos", "use_time_signatures", "use_sustain_pedals", "use_programs",
              "use_pitchdrum_tokens", "remove_duplicated_notes", "encode_ids_split"]:
        assert mine[k] == ref[k], k
    assert len(load_tok(p).tsd) == 676
