"""Task 18: audio rendering (fluidsynth mocked) and the pairwise listening test (design, Bradley-Terry, CIs)."""
import importlib.util
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.io import wavfile

from jazzloop import guard
from jazzloop.corpus import TokenStore
from jazzloop.midi_io import write_midi
from jazzloop.notes import QNOTE_DTYPE
from jazzloop.tokenizer import Tok, build_tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _script(name):
    spec = importlib.util.spec_from_file_location(f"lt_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def lt():
    return _script("listening_test")


@pytest.fixture(scope="module")
def ra():
    return _script("render_audio")


# ---------------------------------------------------------------- design

def test_design_balanced(lt):
    d = lt.build_design(n_listeners=12, n_prompts=8, seed=3)
    assert len(d) == 12 * 24
    for _, g in d.groupby("listener"):
        assert len(g) == 24 and sorted(g["trial"]) == list(range(24))
        assert (g.groupby("pair_type").size() == 4).all() and g["pair_type"].nunique() == 6
        assert (g.groupby("prompt").size() >= 2).all() and g["prompt"].nunique() == 8
        assert not g.duplicated(["pair_type", "prompt"]).any()  # a type never repeats a prompt
        for k, (i, j) in enumerate(lt.PAIR_TYPES):
            s = g[g["pair_type"] == k]
            assert all({a, b} == {i, j} for a, b in zip(s["sys_a"], s["sys_b"]))
    assert d["sys_a"].lt(d["sys_b"]).between(0, 1).all()
    assert 0.3 < d["sys_a"].lt(d["sys_b"]).mean() < 0.7  # sides are randomised
    assert lt.build_design(12, 8, 3).equals(d)  # seeded


# ---------------------------------------------------------------- Bradley-Terry

def test_bt_recovers_order(lt):
    rng = np.random.default_rng(0)
    true = np.array([2.0, 1.0, 0.0, -1.0])  # A > B > C > D
    w, lo = [], []
    for _ in range(600):
        i, j = rng.choice(4, 2, replace=False)
        p = 1 / (1 + np.exp(true[j] - true[i]))
        (a, b) = (i, j) if rng.random() < p else (j, i)
        w.append(a)
        lo.append(b)
    s = lt.bt_strengths(w, lo)
    assert list(np.argsort(-s)) == [0, 1, 2, 3]
    assert np.allclose(np.diff(s[[0, 1, 2, 3]]), -1.0, atol=0.45)


def test_bt_bootstrap_by_listener_orders_systems(lt):
    rows = []
    rng = np.random.default_rng(1)
    for l in range(10):
        for t in range(24):
            i, j = lt.PAIR_TYPES[t % 6]
            win_first = rng.random() < 0.85  # lower index (stronger) mostly wins
            rows.append(dict(listener=l, trial=t, pair_type=t % 6, sys_a=i, sys_b=j, pref="A" if win_first else "B"))
    d = lt.trials_from_answers(pd.DataFrame(rows).drop(columns="pref"), pd.DataFrame(rows)[["listener", "trial", "pref"]])
    bt = lt.bt_bootstrap(d, n_boot=50, seed=0)
    assert list(np.argsort(-bt["strength"])) == [0, 1, 2, 3]
    assert (bt["lo"] <= bt["strength"] + 1e-9).all() and (bt["hi"] >= bt["strength"] - 1e-9).all()


# ---------------------------------------------------------------- CIs

def test_pair_ci_by_listener(lt):
    """Listeners with consistent but opposite tastes: the pooled binomial treats 40 judgements as independent;
    the listener bootstrap sees only 10 independent units and is wider."""
    listeners = np.repeat(np.arange(10), 4)
    value = np.repeat([1.0] * 5 + [0.0] * 5, 4)  # five listeners always pick the first system, five never
    r = lt.share_ci(value, listeners, n_boot=2000, seed=0)
    n = len(value)
    pooled_half = 1.96 * np.sqrt(0.5 * 0.5 / n)
    assert r["share"] == 0.5
    assert (r["hi"] - r["lo"]) / 2 > 1.5 * pooled_half
    # and one extreme listener among 50 % listeners still moves the share to the listener-weighted mean
    v2 = np.concatenate([np.ones(4), np.tile([1.0, 0.0, 1.0, 0.0], 9)])
    r2 = lt.share_ci(v2, np.repeat(np.arange(10), 4), n_boot=500, seed=0)
    assert abs(r2["share"] - 22 / 40) < 1e-12 and r2["lo"] < r2["share"] < r2["hi"]


def test_holm_and_significance(lt):
    assert np.allclose(lt.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert lt.holm([0.5, 0.9]).max() <= 1.0
    listeners = np.repeat(np.arange(12), 4)
    r = lt.share_ci(np.ones(48), listeners, n_boot=500, seed=0)
    assert r["share"] == 1.0 and r["lo"] == 1.0 and r["p"] < 0.01


# ---------------------------------------------------------------- audio

def _fake_fluidsynth(path: Path, seconds=1.0, amp=3000) -> Path:
    path.write_text(f"""#!{sys.executable}
import sys, numpy as np
from scipy.io import wavfile
a = sys.argv
out = a[a.index('-F') + 1]
t = np.arange(int(44100 * {seconds})) / 44100
wavfile.write(out, 44100, (np.sin(2 * np.pi * 440 * t) * {amp}).astype(np.int16))
""")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_render_command_and_loudness(ra, tmp_path):
    mid, sf2 = tmp_path / "a.mid", tmp_path / "x.sf2"
    mid.write_bytes(b"x")
    sf2.write_bytes(b"x")
    cmd = ra.fluidsynth_cmd(mid, tmp_path / "o.wav", "fs", sf2)
    assert cmd == ["fs", "-ni", "-R", "0", "-C", "0", "-g", "0.5", "-r", "44100", "-T", "wav", "-F",
                   str(tmp_path / "o.wav"), str(sf2), str(mid)]
    fs = _fake_fluidsynth(tmp_path / "fs")
    out = ra.render(mid, tmp_path / "sub" / "o.wav", fs, sf2)
    rate, x = ra.read_wav_float(out)
    import pyloudnorm as pyln
    assert rate == 44100 and abs(pyln.Meter(rate).integrated_loudness(x) - (-23.0)) < 0.1
    # a hot signal gets its gain limited (peak <= 0.99) instead of clipping
    hot = _fake_fluidsynth(tmp_path / "fs_hot", amp=32000)
    _, y = ra.read_wav_float(ra.render(mid, tmp_path / "hot.wav", hot, sf2))
    assert np.abs(y).max() <= 0.99 + 1e-6


def test_render_missing_tools_fail_clearly(ra, tmp_path, capsys):
    mid = tmp_path / "a.mid"
    mid.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="FluidSynth binary"):
        ra.render(mid, tmp_path / "o.wav", tmp_path / "nope", tmp_path / "nope.sf2")
    assert ra.main([str(mid), str(tmp_path / "o.wav"), "--fluidsynth", str(tmp_path / "nope"),
                    "--sf2", str(tmp_path / "nope.sf2")]) == 1
    assert "FluidSynth binary not found" in capsys.readouterr().err


# ---------------------------------------------------------------- build end to end (fake FluidSynth)

def _notes(n, step, dur, t0=0):
    q = np.empty(n, dtype=QNOTE_DTYPE)
    q["onset"], q["dur"] = t0 + step * np.arange(n), dur
    q["pitch"], q["vel"] = 60 + np.arange(n) % 12, 64
    return q


@pytest.fixture
def corpus(tmp_path):
    tok = Tok(build_tokenizer())
    n = 12
    prompts, conts, ids = [], [], []
    for i in range(n):
        p = tok.snap(_notes(40, 25, 20))  # 10 s of prompt
        c = tok.snap(_notes(120, 25, 20, t0=40 * 25))  # 30 s of continuation
        pe, ce = tok.encode(p), tok.encode(c)
        prompts.append(pe[:300])
        conts.append(ce[:400])
        ids.append(np.concatenate([pe, ce]))
    L = min(map(len, prompts))
    split = ["val"] * n
    pieces = pd.DataFrame(dict(piece_id=[str(i) for i in range(n)], artist=[f"a{i % 6}" for i in range(n)],
                               group=[f"g{i}" for i in range(n)], split=split))
    TokenStore.write(tmp_path / "data" / "pijama" / "tokens", ids, pieces)
    seam = 300
    # real prompts: the first `seam` tokens of each piece; cont: the next 400
    P = np.stack([x[:seam] for x in ids]).astype(np.int64)
    C = np.stack([x[seam:seam + 400] for x in ids]).astype(np.int64)
    np.savez(tmp_path / "val_prompts.npz", prompts=P, cont=C, piece_id=np.arange(n), offset=np.zeros(n, np.int64),
             split=np.array("val"))
    for sysname in ("g20", "l4", "lr"):
        d = tmp_path / "gen" / sysname
        d.mkdir(parents=True)
        for i in range(n):
            write_midi(tok.snap(_notes(100, 30, 25)), d / f"p{i:03d}_s0.mid")
    return tmp_path, tok, P


def test_make_fragment_window(lt, corpus):
    _, tok, P = corpus
    cont = tok.snap(_notes(100, 30, 25))  # 30 s of notes, onsets 0..2970
    frag = lt.make_fragment(P[0], cont, tok)
    assert frag["onset"].min() >= 0 and frag["onset"].min() < 100
    assert (frag["onset"] < 2500).all() and (frag["onset"] + frag["dur"]).max() <= 2500
    assert len(frag) > 0


def test_build_and_analyze(lt, corpus, tmp_path_factory):
    root, tok, _ = corpus
    fs = _fake_fluidsynth(root / "fs")
    sf2 = root / "x.sf2"
    sf2.write_bytes(b"x")
    out = root / "listening"
    args = ["build", "--prompts", str(root / "val_prompts.npz"), "--gen-g20", str(root / "gen/g20"),
            "--gen-l4", str(root / "gen/l4"), "--gen-lr", str(root / "gen/lr"), "--listeners", "3", "--n-prompts", "5",
            "--out", str(out), "--data", str(root / "data"), "--tokenizer", str(root / "none.json"),
            "--sf2", str(sf2), "--fluidsynth", str(fs)]
    assert lt.main(args) == 0
    design = pd.read_csv(out / "design.csv")
    clips = pd.read_csv(out / "clips.csv")
    assert len(design) == 3 * 24 and len(clips) == 5 * 4 and len(list(out.glob("*.wav"))) == 20
    assert not (out / "_tmp").exists()
    assert clips["pianist"].nunique() == 5  # distinct pianists
    html = (out / "index.html").read_text()
    assert "Real" not in html and "G20" not in html and "L4" not in html  # blind: no system names
    assert all(Path(out / f).is_file() for f in design["file_a"])
    rate, _ = wavfile.read(str(out / design["file_a"][0]))
    assert rate == 44100
    # simulated listeners: system strength Real > G20 > L4 > Lr
    rng = np.random.default_rng(0)
    ans = pd.DataFrame(dict(listener=design["listener"], trial=design["trial"],
                            pref=np.where((design["sys_a"] < design["sys_b"]) ^ (rng.random(len(design)) < 0.1), "A", "B"),
                            human=np.where(design["sys_a"] == 0, "A", "B")))
    ans.to_csv(root / "ans.csv", index=False)
    md = root / "listening.md"
    assert lt.main(["analyze", str(root / "ans.csv"), "--design", str(out / "design.csv"), "--out", str(md),
                    "--n-boot", "100"]) == 0
    text = md.read_text()
    assert "Real vs G20" in text and "p_holm" in text and "70-77" in text and "Bradley" in text


def test_build_uses_guard(lt, corpus, monkeypatch):
    root, _, _ = corpus
    z = dict(np.load(root / "val_prompts.npz"))
    z["split"] = np.array("test")
    np.savez(root / "test_prompts.npz", **z)
    monkeypatch.setattr(guard, "RESULTS_DIR", root / "no_results")
    fs = _fake_fluidsynth(root / "fs")
    sf2 = root / "x.sf2"
    sf2.write_bytes(b"x")
    rc = lt.main(["build", "--prompts", str(root / "test_prompts.npz"), "--gen-g20", str(root / "gen/g20"),
                  "--gen-l4", str(root / "gen/l4"), "--gen-lr", str(root / "gen/lr"), "--out", str(root / "o"),
                  "--data", str(root / "data"), "--sf2", str(sf2), "--fluidsynth", str(fs)])
    assert rc == 1 and not (root / "o").exists()


def test_build_without_tools_fails_clearly(lt, tmp_path, capsys):
    assert lt.main(["build", "--prompts", "p.npz", "--gen-g20", "a", "--gen-l4", "b", "--gen-lr", "c",
                    "--sf2", str(tmp_path / "no.sf2"), "--fluidsynth", str(tmp_path / "nofs")]) == 1
    assert "not found" in capsys.readouterr().err
