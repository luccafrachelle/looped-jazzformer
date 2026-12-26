import numpy as np
import pytest

from jazzloop.fingerprint import FP_MAIN, FP_NOVOTE, RefIndex, grams, skyline
from jazzloop.notes import NOTE_DTYPE


def piece(seed, n=600):
    """Synthetic piece: random walk melody with ~120 ms mean spacing, plus occasional chord tones."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.integers(60, 240, n))
    p = np.clip(60 + np.cumsum(rng.integers(-4, 5, n)), 30, 100)
    x = np.zeros(n, dtype=NOTE_DTYPE)
    x["onset_ms"], x["pitch"] = t, p
    x["dur_ms"], x["vel"] = rng.integers(80, 600, n), rng.integers(40, 100, n)
    return x


def fp(x, cfg):
    return grams(x, n_gram=cfg["n_gram"], win_ms=cfg["win_ms"])


def score(ref, q, cfg, extra_refs=()):
    refs = [(0, *fp(ref, cfg))] + [(i + 1, *fp(r, cfg)) for i, r in enumerate(extra_refs)]
    idx = RefIndex.build(refs)
    res = dict(idx.query(*fp(q, cfg), vote=cfg["vote"]))
    return res.get(0, 0.0), res


CFGS = [FP_MAIN, FP_NOVOTE]


def test_skyline_groups_chord():
    x = np.zeros(4, dtype=NOTE_DTYPE)
    x["onset_ms"] = [0, 20, 40, 500]
    x["pitch"] = [60, 72, 65, 50]
    t, p = skyline(x, win_ms=50)
    assert t.dtype == np.float64 and p.dtype == np.int16
    assert t.tolist() == [0.0, 0.5] and p.tolist() == [72, 50]


@pytest.mark.parametrize("cfg", CFGS)
def test_self_match_high(cfg):
    x = piece(1)
    assert score(x, x, cfg)[0] >= 0.9


@pytest.mark.parametrize("cfg", CFGS)
def test_time_offset_invariant(cfg):
    x = piece(2)
    y = x.copy()
    y["onset_ms"] += 37300
    assert abs(score(x, y, cfg)[0] - score(x, x, cfg)[0]) <= 0.02


def test_jitter_robust():
    rng = np.random.default_rng(5)
    x = piece(3)
    y = x.copy()
    y["onset_ms"] = np.maximum(0, y["onset_ms"] + rng.integers(-15, 16, len(y)))
    y = np.sort(y, order="onset_ms")
    y["dur_ms"] = rng.integers(50, 900, len(y))
    y["vel"] = rng.integers(30, 120, len(y))
    assert score(x, y, FP_MAIN)[0] >= 0.5


@pytest.mark.parametrize("cfg", CFGS)
def test_unrelated_low(cfg):
    refs = [piece(100 + i) for i in range(20)]
    q = piece(999)
    idx = RefIndex.build([(i, *fp(r, cfg)) for i, r in enumerate(refs)])
    res = idx.query(*fp(q, cfg), vote=cfg["vote"], min_score=0.0)
    assert max([s for _, s in res], default=0.0) < cfg["threshold"]


def test_max_df_filter():
    shared = np.uint64(12345)
    refs = [(i, np.array([shared, np.uint64(1000 + i)], dtype=np.uint64), np.array([0.0, 1.0], dtype=np.float32)) for i in range(25)]
    idx = RefIndex.build(refs, max_df=20)
    assert shared not in idx.hashes
    assert len(idx.hashes) == 25
    assert RefIndex.build(refs, max_df=25).hashes.size == 50


def test_novote_survives_speed_change():
    x = piece(4)
    y = x.copy()
    y["onset_ms"] = np.rint(y["onset_ms"] * 1.06)
    assert score(x, y, FP_NOVOTE)[0] >= FP_NOVOTE["threshold"]


@pytest.mark.parametrize("cfg", CFGS)
def test_transposed_not_detected(cfg):
    x = piece(5)
    y = x.copy()
    y["pitch"] += 2
    assert score(x, y, cfg)[0] < cfg["threshold"]


def test_save_load_roundtrip_and_ranking(tmp_path):
    cfg = FP_MAIN
    a, b = piece(7), piece(8)
    idx = RefIndex.build([(10, *fp(a, cfg)), (20, *fp(b, cfg))])
    idx.save(tmp_path / "i.npz")
    idx2 = RefIndex.load(tmp_path / "i.npz")
    r1, r2 = idx.query(*fp(a, cfg)), idx2.query(*fp(a, cfg))
    assert r1 == r2 and r1[0][0] == 10


@pytest.mark.data
def test_calibration_thresholds():
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, "scripts/calibrate_fingerprint.py", "data/raw/pijama/midi_hawthorne.zip",
         "data/raw/pijama/midi_kong.zip", "data/raw/pijama/pijama.csv"],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
