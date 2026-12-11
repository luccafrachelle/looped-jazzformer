import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from jazzloop import guard
from jazzloop.music_metrics import (
    chord_degree,
    chord_tone_ratio,
    clip_metrics,
    estimate_chords,
    harmonic_change_peaks,
    hcdf,
    hcdf_contrast,
    hcdf_downbeat_ratio,
    onset_groups,
    overlap_area,
    pc_entropy,
    repetition_rate,
    wasserstein_norm,
)
from jazzloop.notes import QNOTE_DTYPE

ROOT = Path(__file__).resolve().parents[1]
MAJ, MIN = (0, 4, 7), (0, 3, 7)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _q(rows):
    """rows: (onset_ticks, dur_ticks, pitch, vel)."""
    return np.array([tuple(int(x) for x in r) for r in rows], dtype=QNOTE_DTYPE)


def _chord(root, shape, onset, dur, vel=80):
    return [(onset, dur, 60 + root + k, vel) for k in shape]


def _random_chords(rng, n):
    """n consecutive distinct (root, shape) pairs."""
    out, prev = [], None
    while len(out) < n:
        c = (int(rng.integers(12)), MAJ if rng.random() < 0.5 else MIN)
        if c != prev:
            out.append(c)
            prev = c
    return out


def _sort(rows):
    q = _q(rows)
    return q[np.lexsort((q["pitch"], q["onset"]))]


# ---------------------------------------------------------------- HCDF


def test_hcdf_detects_change():
    q = _sort(_chord(0, MAJ, 0, 200) + _chord(6, MAJ, 200, 200))
    h = hcdf(q)
    t_peak = np.argmax(h) * 0.05
    assert abs(t_peak - 2.0) <= 0.15


def test_hcdf_constant_flat():
    q = _sort(_chord(0, MAJ, 0, 400))
    h = hcdf(q)
    assert h[2:-2].max() < 0.05


def test_harmonic_change_peaks_local_maxima():
    h = np.array([0, 1, 0, 0, 5, 0, 0, 3, 0, 0], float)
    pk = harmonic_change_peaks(h, pct=80)
    assert pk.tolist() == [4, 7]


def _downbeat_piece(rng, n_bars, aligned, bar_s=2.0, beat_s=0.5):
    """Chords restruck on every beat; changes on downbeats (aligned) or at random times."""
    total = n_bars * bar_s
    if aligned:
        changes = np.arange(n_bars + 1) * bar_s
    else:
        changes = np.concatenate([[0.0], np.sort(rng.uniform(0, total, n_bars - 1)), [total]])
    chords = _random_chords(rng, len(changes) - 1)
    rows = []
    for (a, b), (root, shape) in zip(zip(changes[:-1], changes[1:]), chords):
        t = a
        while t < b - 1e-9:
            e = min(b, np.floor(t / beat_s + 1 + 1e-9) * beat_s)
            on, off = int(round(t * 100)), int(round(e * 100))
            if off > on:
                rows += _chord(root, shape, on, off - on)
            t = e
    downbeats = np.arange(n_bars) * bar_s
    return _sort(rows), downbeats, (0.0, total)


def test_hcdf_downbeat_ratio():
    rng = np.random.default_rng(0)
    q, db, span = _downbeat_piece(rng, 50, aligned=True)
    r = hcdf_downbeat_ratio(q, db, span)
    assert r["ratio"] > 2
    assert {"rate_in", "rate_out", "peaks_in", "frames_in", "peaks_out", "frames_out"} <= set(r)
    q, db, span = _downbeat_piece(rng, 500, aligned=False)
    r = hcdf_downbeat_ratio(q, db, span)
    assert 0.7 <= r["ratio"] <= 1.3


def test_hcdf_downbeat_ratio_pitch_classes_keep_rhythm():
    rng = np.random.default_rng(1)
    q, db, span = _downbeat_piece(rng, 50, aligned=True)
    real = hcdf_downbeat_ratio(q, db, span)
    pcs = rng.integers(0, 12, len(q))
    shuf = hcdf_downbeat_ratio(q, db, span, pitch_classes=pcs)
    assert shuf["frames_in"] == real["frames_in"] and shuf["frames_out"] == real["frames_out"]
    assert shuf["ratio"] < real["ratio"]


def _contrast_pieces(random_real, seed=0):
    """Chords change on downbeats; a melody note of random pitch on every beat keeps peaks off the downbeats too."""
    rng = np.random.default_rng(seed)
    pieces = []
    for i in range(30):
        q, db, span = _downbeat_piece(rng, 20, aligned=True)
        mel = [(b * 50, 50, 72 + int(rng.integers(12)), 80) for b in range(4 * 20)]
        q = _sort([tuple(x) for x in q.tolist()] + mel)
        if random_real:
            q = q.copy()
            q["pitch"] = 60 + rng.integers(0, 12, len(q))
        pieces.append((q, db, span, f"pianist{i % 6}"))
    return pieces


def test_hcdf_contrast():
    res = hcdf_contrast(_contrast_pieces(False), n_shuffles=20, n_boot=2000, seed=0)
    assert res["contrast"] > 0 and res["lo"] > 0 and res["passes"] is True
    assert res["n_pieces"] == 30 and res["n_pianists"] == 6
    assert res["contrast"] == pytest.approx(res["ratio_real"] - res["ratio_shuffled"])
    assert res["n_boot_dropped"] == 0
    # null: random pitch classes as the 'real' ones; robust to the RNG order (no single seed's CI coverage)
    null = hcdf_contrast(_contrast_pieces(True), n_shuffles=20, n_boot=2000, seed=0)
    assert abs(null["contrast"]) < 0.1 * res["contrast"]
    assert abs(null["contrast"]) < 0.3


def test_hcdf_contrast_counts_dropped_resamples():
    # chords change only on downbeats, no other notes: no peak outside the windows -> infinite ratios, all dropped
    rng = np.random.default_rng(0)
    pieces = [(*_downbeat_piece(rng, 10, aligned=True), f"p{i % 3}") for i in range(6)]
    res = hcdf_contrast(pieces, n_shuffles=3, n_boot=200, seed=0)
    assert res["n_boot_dropped"] == 200
    assert np.isnan(res["lo"]) and res["passes"] is False


# ---------------------------------------------------------------- set_h5_mode


def test_set_h5_mode_guards(tmp_path, monkeypatch):
    results = tmp_path / "results"
    runs = tmp_path / "runs"
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    mod = _load_script("set_h5_mode")
    results.mkdir()
    (runs / "smoke_gpt512").mkdir(parents=True)
    # missing hcdf_validation.json -> refuse
    assert mod.main(["--mode", "confirmatory"]) == 1
    assert not (results / "h5_mode.json").exists()
    val = results / "hcdf_validation.json"
    val.write_text(json.dumps({"passes": True}))
    # only smoke runs -> ok
    assert mod.main(["--mode", "confirmatory"]) == 0
    out = json.loads((results / "h5_mode.json").read_text())
    assert out["mode"] == "confirmatory"
    assert out["hcdf_validation_sha256"] == hashlib.sha256(val.read_bytes()).hexdigest()
    assert out["date"]
    # already fixed -> refuse without --force, overwrite with it
    before = (results / "h5_mode.json").read_bytes()
    assert mod.main(["--mode", "exploratory"]) == 1
    assert (results / "h5_mode.json").read_bytes() == before
    assert mod.main(["--mode", "exploratory", "--force"]) == 0
    assert json.loads((results / "h5_mode.json").read_text())["mode"] == "exploratory"
    # a non-smoke run -> refuse even with --force, file unchanged
    (runs / "sweep_x").mkdir()
    before = (results / "h5_mode.json").read_bytes()
    assert mod.main(["--mode", "confirmatory", "--force"]) == 1
    assert (results / "h5_mode.json").read_bytes() == before
    with pytest.raises(SystemExit):
        mod.main(["--mode", "other"])


# ---------------------------------------------------------------- per-clip metrics


def test_onset_groups_tolerance():
    q = _q([(o, 10, 60 + k, 80) for k, o in enumerate([0, 1, 2, 3, 10])])
    assert onset_groups(q).tolist() == [0, 0, 0, 0, 1]
    q = _q([(0, 10, 60, 80), (4, 10, 62, 80)])
    assert onset_groups(q).tolist() == [0, 1]
    # chained: the window is anchored at the group's first onset, not the previous note
    q = _q([(o, 10, 60 + k, 80) for k, o in enumerate([0, 2, 4, 6])])
    assert onset_groups(q).tolist() == [0, 0, 1, 1]


def test_pc_entropy():
    q = _q([(i * 25, 20, 60, 80) for i in range(40)])
    assert pc_entropy(q, 2.0) == pytest.approx(0.0)
    q = _q([(i * 10, 10, 60 + i % 12, 80) for i in range(48)])
    assert pc_entropy(q, 8.0) == pytest.approx(np.log2(12))
    m = clip_metrics(q)
    assert m["pc_entropy_8s"] == pytest.approx(np.log2(12))


def test_repetition_rate():
    motif = [2, -1, 3, -4, 5, 1]
    assert repetition_rate(np.array(motif * 10)) > 0.8
    rng = np.random.default_rng(0)
    assert repetition_rate(rng.integers(-12, 13, 60)) < 0.2


def test_overlap_area():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 500)
    assert overlap_area(x, x) == pytest.approx(1.0, abs=0.01)
    assert overlap_area(x, x + 20) < 0.05
    y = rng.normal(0, 2, 500)
    assert wasserstein_norm(y, y) == pytest.approx(0.0)
    assert wasserstein_norm(x + 2 * y.std(), y) == pytest.approx(2.0, abs=0.15)


def test_chord_estimate_and_degree():
    q = _sort([(0, 100, p, 80) for p in (60, 64, 67, 71)])
    chords = estimate_chords(q)
    assert [(r, k) for _, r, k in chords] == [(0, "maj7")]
    assert chord_degree(64, 0, "maj7") == "third"
    assert chord_degree(71, 0, "maj7") == "seventh"
    assert chord_degree(60, 0, "maj7") == "root"
    assert chord_degree(55, 0, "maj7") == "fifth"
    assert chord_degree(66, 0, "maj7") == "non_chord"
    q2 = _sort([(0, 100, p, 80) for p in (60, 64, 67, 71)] + [(50, 10, 66, 40)])
    assert chord_tone_ratio(q2, chords) == pytest.approx(4 / 5)


def test_clip_metrics_keys_and_values():
    rng = np.random.default_rng(0)
    q, _, _ = _downbeat_piece(rng, 10, aligned=True)
    m = clip_metrics(q, prompt_q=q)
    keys = ("notes_per_s polyphony pitch_mean pitch_std pitch_range pc_entropy_2s pc_entropy_8s log_ioi log_dur "
            "vel_mean vel_std top_intervals repetition_4gram hcdf_peaks_per_s tonal_consistency").split()
    assert set(m) == set(keys)
    assert m["tonal_consistency"] == pytest.approx(1.0)
    assert m["polyphony"] == pytest.approx(3.0)
    assert m["notes_per_s"] == pytest.approx(len(q) / 20.0)
    assert m["vel_mean"] == pytest.approx(80.0) and m["vel_std"] == pytest.approx(0.0)
    for k in ("log_ioi", "log_dur", "top_intervals"):
        assert isinstance(m[k], np.ndarray)
    assert np.allclose(m["log_ioi"], np.log(0.5))
    assert np.isnan(clip_metrics(q)["tonal_consistency"])


# ---------------------------------------------------------------- scripts


def test_validate_hcdf_script(tmp_path, monkeypatch):
    import pandas as pd

    from jazzloop.corpus import NoteStore
    from jazzloop.notes import NOTE_DTYPE

    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    rng = np.random.default_rng(0)
    notes, rows, dbs = [], [], []
    for i in range(8):
        q, db, span = _downbeat_piece(rng, 12, aligned=True)
        q = _sort([tuple(x) for x in q.tolist()] + [(b * 50, 50, 72 + int(rng.integers(12)), 80) for b in range(48)])
        n = np.empty(len(q), dtype=NOTE_DTYPE)
        n["onset_ms"], n["dur_ms"] = q["onset"] * 10, q["dur"] * 10
        n["pitch"], n["vel"] = q["pitch"], q["vel"]
        notes.append(n)
        rows.append(dict(piece_id=f"p{i}", group=f"pianist{i % 4}", beat_start_s=span[0], beat_end_s=span[1]))
        dbs.append(pd.DataFrame(dict(piece_id=f"p{i}", t_s=db)))
    rows.append(dict(piece_id="nobeats", group="pianist0", beat_start_s=np.nan, beat_end_s=np.nan))
    notes.append(notes[0])
    data = tmp_path / "jtd"
    NoteStore.write(data / "notes", pd.DataFrame(rows), notes)
    pd.concat(dbs).to_parquet(data / "downbeats.parquet", index=False)
    mod = _load_script("validate_hcdf")
    assert mod.main(["--data", str(data), "--n-shuffles", "5", "--n-boot", "500"]) == 0
    res = json.loads((tmp_path / "results" / "hcdf_validation.json").read_text())
    assert res["n_pieces"] == 8 and res["n_pianists"] == 4 and res["n_skipped"] == 1
    assert res["passes"] is True and res["lo"] > 0
    for k in ("ratio_real", "ratio_shuffled", "contrast", "lo", "hi", "ratio_ge_1_2", "n_boot_dropped"):
        assert k in res


def test_music_metrics_script(tmp_path, tok, tok_path):
    rng = np.random.default_rng(0)
    P, C = [], []
    for _ in range(3):
        q, _, _ = _downbeat_piece(rng, 8, aligned=True)
        ids = tok.encode(tok.snap(q)).astype(np.int64)
        P.append(ids[:200])
        C.append(ids[200:400])
    prompts = tmp_path / "val_prompts.npz"
    np.savez(prompts, prompts=np.stack(P), cont=np.stack(C), piece_id=np.arange(3), offset=np.zeros(3, np.int64),
             split=np.array("val"))
    gen = tmp_path / "gen" / "G8"
    gen.mkdir(parents=True)
    ids = np.stack([np.stack([c, c]) for c in C])
    ids[0, 1, 100] = tok.eos
    np.savez(gen / "ids.npz", ids=ids, piece_id=np.arange(3), offset=np.zeros(3, np.int64))
    mod = _load_script("music_metrics")
    out = tmp_path / "metrics"
    assert mod.main(["--gen", str(gen), "--real", str(prompts), "--out", str(out),
                     "--tokenizer", str(tok_path)]) == 0
    import pandas as pd

    g, r = pd.read_parquet(out / "G8.parquet"), pd.read_parquet(out / "real.parquet")
    assert len(g) == 6 and len(r) == 3
    assert g.loc[1, "n_notes"] < g.loc[0, "n_notes"]  # cut at the first EOS
    t = pd.read_csv(out / "G8_vs_real.csv").set_index("metric")
    assert {"notes_per_s", "log_ioi", "tonal_consistency", "chord_tone_ratio", "mean"} <= set(t.index)
    assert "n_notes" not in t.index
    assert bool(t.loc["chord_tone_ratio", "exploratory"]) and not t.drop("chord_tone_ratio")["exploratory"].any()
    core = t.drop(["chord_tone_ratio", "mean"])
    assert len(core) == 15
    assert t.loc["mean", "oa"] == pytest.approx(np.nanmean(core["oa"]))
    assert t.loc["mean", "wasserstein_norm"] == pytest.approx(np.nanmean(core["wasserstein_norm"]))
    assert t.loc["pitch_mean", "oa"] > 0.5 and t.loc["pitch_mean", "wasserstein_norm"] < 0.5


def test_music_metrics_refuses_system_named_real(tmp_path, tok_path, capsys):
    """The system name is the --gen directory name; "real" would overwrite <out>/real.parquet."""
    mod = _load_script("music_metrics")
    gen = tmp_path / "gen" / "real"
    gen.mkdir(parents=True)
    np.savez(tmp_path / "val_prompts.npz", prompts=np.ones((1, 4), np.int64), cont=np.ones((1, 4), np.int64),
             piece_id=np.arange(1), offset=np.ones(1, np.int64), split=np.array("val"))
    assert mod.main(["--gen", str(gen), "--real", str(tmp_path / "val_prompts.npz"), "--out", str(tmp_path / "m"),
                     "--tokenizer", str(tok_path)]) == 1
    assert "real" in capsys.readouterr().err and not (tmp_path / "m").exists()
