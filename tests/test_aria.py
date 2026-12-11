import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_midi_bytes
from jazzloop import aria
from jazzloop.corpus import TokenStore
from jazzloop.fingerprint import FP_MAIN, FP_NOVOTE, RefIndex, grams
from jazzloop.midi_io import read_midi
from jazzloop.notes import NOTE_DTYPE, clean, quantize

ROOT = Path(__file__).resolve().parents[1]
TPS = 768  # ticks per second at tpq 384, 120 BPM


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _h(fid: str) -> int:
    return int(hashlib.sha1(fid.encode()).hexdigest()[:8], 16)


def _find_ids(pred, n, start=1000):
    out, i = [], start
    while len(out) < n:
        if pred(str(i)):
            out.append(str(i))
        i += 1
    return out


def _melody(k, seed, alpha=1.0, alter=0.0, rubato=0.0):
    """Monophonic melody in ms (NOTE_DTYPE). ``alter``/``rubato`` make 'another performance' of seed's tune."""
    rng = np.random.default_rng(seed)
    gaps, p, d = rng.uniform(0.15, 0.35, k), rng.integers(40, 90, k), rng.uniform(0.1, 0.3, k)
    r2 = np.random.default_rng(seed + 1000)
    if alter:
        p = np.where(r2.random(k) < alter, r2.integers(40, 90, k), p)
    if rubato:
        gaps = gaps * np.exp(r2.normal(0, rubato, k))
    n = np.empty(k, NOTE_DTYPE)
    n["onset_ms"] = np.rint((0.5 + np.cumsum(gaps)) * alpha * 1000)
    n["dur_ms"] = np.rint(d * alpha * 1000)
    n["pitch"], n["vel"] = p, rng.integers(30, 110, k)
    return n


def _midi(n) -> bytes:
    return make_midi_bytes([(int(round(o * TPS / 1000)), max(1, int(round(d * TPS / 1000))), int(p), int(v))
                            for o, d, p, v in zip(n["onset_ms"], n["dur_ms"], n["pitch"], n["vel"])])


def _expected_ids(data: bytes, tok) -> np.ndarray:
    body = tok.encode(tok.snap(quantize(clean(read_midi(data, fold_pedal=True)))))
    return np.concatenate([[tok.bos], body, [tok.eos]]).astype(np.uint16)


def _add(tf, name, data: bytes):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _write_refs(fp_dir: Path, refs):
    fp_dir.mkdir(parents=True, exist_ok=True)
    for cfg, fname in ((FP_MAIN, "ref_main.npz"), (FP_NOVOTE, "ref_novote.npz")):
        RefIndex.build([(i, *grams(n, n_gram=cfg["n_gram"], win_ms=cfg["win_ms"])) for i, n in enumerate(refs)]
                       ).save(fp_dir / fname)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    """Synthetic Aria tar: metadata.json first, a non-MIDI member, a directory, then 9 MIDIs."""
    d = tmp_path_factory.mktemp("aria")
    ref_a, ref_b = _melody(400, 11), _melody(3000, 12)
    _write_refs(d / "fp", [ref_a, ref_b, _melody(300, 13)])
    pd.DataFrame(dict(ref_id=[0, 1, 2], source=["PiJAMA", "PiJAMA", "JTD"], piece_id=["1", "2", "j1"],
                      transcription=["hawthorne", "kong", "jtd"])).to_parquet(d / "fp" / "ref_meta.parquet")
    held = _find_ids(lambda f: aria.is_heldout(f), 3)
    rt = _find_ids(lambda f: _h(f) % 650 == 1 and not aria.is_heldout(f), 1)
    train = _find_ids(lambda f: not aria.is_heldout(f) and _h(f) % 650 != 1, 5)
    same_rec = _melody(400, 21)
    files = {  # file_id -> (seg, audio_score, notes or raw bytes, genre)
        "corrupt": (train[0], 0, 0.95, b"MThd\x00\x00\x00\x06garbage-not-a-midi", "classical"),
        "low": (train[1], 0, 0.5, _midi(_melody(200, 30)), "classical"),
        "copy": (train[2], 0, 0.97, _midi(ref_a), "jazz"),
        "stretched": (train[3], 1, 0.96, _midi(_melody(3000, 12, alpha=1.06)), "jazz"),
        "same_train": (train[4], 0, 0.93, _midi(same_rec), "pop"),
        "same_held": (held[0], 0, 0.93, _midi(same_rec), "pop"),
        "held_ok": (held[1], 0, 0.99, _midi(_melody(300, 40)), None),
        "rt": (rt[0], 2, 0.92, _midi(_melody(250, 50)), "classical"),
        "held_leak": (held[2], 0, 0.98, _midi(ref_a), "jazz"),  # held-out file that is a PiJAMA recording
    }
    meta = {}
    for fid, seg, score, _, genre in files.values():
        m = {"performer": "tatum"} if fid == train[2] else {}
        if genre:
            m["genre"] = genre
        meta.setdefault(fid, {"metadata": m, "audio_scores": {}})["audio_scores"][str(seg)] = score
    tar = d / "aria.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        _add(tf, "tests.json", b"{}")
        _add(tf, "metadata.json", json.dumps(meta).encode())
        di = tarfile.TarInfo("data/zz")
        di.type = tarfile.DIRTYPE
        tf.addfile(di)
        for fid, seg, _, data, _ in files.values():
            _add(tf, f"data/{fid[:2]}/{fid}_{seg}.mid", data)
    # second tar for the abort paths: 5 members, #1 and #3 make the patched worker crash or hang
    tar2 = d / "aria_bad.tar.gz"
    ids2 = _find_ids(lambda f: not aria.is_heldout(f), 5, start=70000)
    meta2 = {f: {"metadata": {}, "audio_scores": {"0": 0.95}} for f in ids2}
    with tarfile.open(tar2, "w:gz") as tf:
        _add(tf, "metadata.json", json.dumps(meta2).encode())
        for i, f in enumerate(ids2):
            _add(tf, f"data/{f[:2]}/{f}_0.mid", b"BOOM" if i in (1, 3) else _midi(_melody(60, 300 + i)))
    bad = [f"data/{ids2[i][:2]}/{ids2[i]}_0.mid" for i in (1, 3)]
    return dict(dir=d, tar=tar, files=files, tar_bad=tar2, bad_members=bad)


def _tok_json(tok, d: Path) -> Path:
    p = d / "tsd10ms.json"
    if not p.exists():
        tok.tsd.save(p)
    return p


def _build(synth, tok, out, results, extra=()):
    ba = _load_script("build_aria")
    argv = ["--tar", str(synth["tar"]), "--workers", "2", "--out", str(out), "--fingerprint", str(synth["dir"] / "fp"),
            "--tokenizer", str(_tok_json(tok, synth["dir"])), "--results", str(results), "--min-free-gb", "0", *extra]
    return ba.main(argv)


def test_member_name_parsing():
    assert aria.parse_member_name("data/ab/123456_0.mid") == ("123456", 0)
    assert aria.parse_member_name("data/12/12345_17.mid") == ("12345", 17)
    assert aria.parse_member_name("aria-midi-v1-pruned-ext/data/ab/987_3.mid") == ("987", 3)  # nested
    for bad in ("metadata.json", "tests.json", "data/ab/123.mid", "data/abc/1_0.mid", "data/ab/1_0.midi",
                "data/ab/1_x.mid", "data/ab/sub/1_0.mid", "other/ab/1_0.mid", "data/ab/1_0.mid/x"):
        assert aria.parse_member_name(bad) is None, bad


def test_heldout_by_file_id():
    fids = [str(i) for i in range(20000)]
    small = [f for f in fids if aria.is_heldout(f, 0.005)]
    big = [f for f in fids if aria.is_heldout(f, 0.01)]
    assert set(small) <= set(big)
    assert 0.003 < len(small) / len(fids) < 0.007 and 0.007 < len(big) / len(fids) < 0.013
    # the split depends on file_id only: every segment of a file lands together
    names = [f"data/{f.zfill(2)[:2]}/{f}_{s}.mid" for f in fids[:3000] for s in range(4)]
    by_file = {}
    for nm in names:
        fid, _ = aria.parse_member_name(nm)
        by_file.setdefault(fid, set()).add(aria.is_heldout(fid))
    assert all(len(v) == 1 for v in by_file.values())
    assert any(v == {True} for v in by_file.values())


def test_metadata_and_tar_stream(synth):
    names = [n for n, _ in aria.iter_tar_members(str(synth["tar"]))]
    assert names[:2] == ["tests.json", "metadata.json"] and "data/zz" not in names and len(names) == 11
    raw = dict(aria.iter_tar_members(str(synth["tar"])))["metadata.json"]
    md = aria.load_metadata(raw)
    fid = synth["files"]["copy"][0]
    assert md[(fid, 0)] == dict(audio_score=0.97, genre="jazz", performer="tatum", composer=None)
    assert md[(synth["files"]["held_ok"][0], 0)]["genre"] is None


def test_stream_build(synth, tok, tmp_path, monkeypatch):
    import jazzloop.guard as guard
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    out = tmp_path / "aria"
    rc = _build(synth, tok, out, tmp_path / "results", ["--val-tokens", "1", "--min-test-tokens", "0"])
    assert rc == 0
    assert (out / "DONE").exists() and not (out / "HELDOUT_SMALL").exists()
    F = synth["files"]
    # corrupt member: logged in skipped.csv, the stream went on (Review Focus 1)
    sk = pd.read_csv(out / "skipped.csv", dtype={"file_id": str})
    assert sk["file_id"].tolist() == [F["corrupt"][0]] and sk["reason"].str.len().min() > 0
    st = TokenStore(out)
    p = st.pieces
    assert list(p.columns[:15]) == ["file_id", "seg", "genre", "performer", "composer", "audio_score", "n_notes",
                                    "n_tokens", "seconds", "leak_main", "leak_novote", "leak_ref", "split",
                                    "in_pool", "group"]
    key = {(r.file_id, int(r.seg)): i for i, r in enumerate(p.itertuples())}
    assert (F["low"][0], 0) not in key and (F["corrupt"][0], 0) not in key  # score 0.5 never dispatched
    assert len(p) == 7
    assert (p["group"] == p["file_id"]).all()
    # stream order is kept
    order = [k for k in ("copy", "stretched", "same_train", "same_held", "held_ok", "rt", "held_leak")]
    assert [key[(F[k][0], F[k][1])] for k in order] == list(range(7))
    c = p.iloc[key[(F["copy"][0], 0)]]
    assert c["leak_main"] >= 0.08 and not c["in_pool"] and c["leak_ref"] == 0 and c["performer"] == "tatum"
    s = p.iloc[key[(F["stretched"][0], 1)]]
    assert s["leak_novote"] >= 0.10 and s["leak_main"] < 0.08 and not s["in_pool"] and s["leak_ref"] == 1
    t = p.iloc[key[(F["same_train"][0], 0)]]
    assert t["split"] == "train" and t["in_pool"] and t["leak_main"] < 0.08
    # held-out: the copy of a train recording is a duplicate; the other one becomes aria_val
    h = p.iloc[key[(F["same_held"][0], 0)]]
    assert h["split"] == "heldout_dup" and h["heldout_score"] >= 0.5 and not h["in_pool"]
    v = p.iloc[key[(F["held_ok"][0], 0)]]
    assert v["split"] == "aria_val" and v["heldout_score"] < 0.08 and pd.isna(v["genre"])
    # a held-out file matching PiJAMA/JTD is drawn out of P-all: never train, val, test nor dedup (ruling)
    lk = p.iloc[key[(F["held_leak"][0], 0)]]
    assert lk["split"] == "heldout_leak" and lk["leak_main"] >= 0.08 and not lk["in_pool"]
    assert pd.isna(lk["heldout_score"])
    assert set(p["split"]) == {"train", "heldout_dup", "aria_val", "heldout_leak"}
    assert TokenStore(out).ids("heldout_leak").tolist() == [key[(F["held_leak"][0], 0)]]
    # tokens == BOS + encode(snap(quantize(clean(read_midi)))) + EOS, computed directly
    for k in order:
        fid, seg, _, data, _ = F[k]
        i = key[(fid, seg)]
        exp = _expected_ids(data, tok)
        np.testing.assert_array_equal(st.get(i), exp)
        assert p["n_tokens"].iloc[i] == len(exp)
    # tokenizer validation sample (sha1 % 650 == 1)
    val = json.loads((tmp_path / "results" / "tokenizer_validation_aria.json").read_text())
    assert val["n_files"] == 1 and val["n_rt_fail"] == 0 and val["ok"] is True
    assert 0 <= val["onset_err_mean_ms"] <= 5


def test_build_refuses_without_jtd_refs(synth, tok, tmp_path, monkeypatch):
    """I1: leak scores need the JTD references; a PiJAMA-only index needs an explicit --no-jtd."""
    import shutil

    import jazzloop.guard as guard
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    fp = tmp_path / "fp"
    shutil.copytree(synth["dir"] / "fp", fp)
    ba = _load_script("build_aria")
    out = tmp_path / "aria"

    def argv(*extra):
        return ["--tar", str(synth["tar"]), "--workers", "2", "--out", str(out), "--fingerprint", str(fp),
                "--tokenizer", str(_tok_json(tok, synth["dir"])), "--results", str(tmp_path / "results"),
                "--min-free-gb", "0", "--val-tokens", "1", "--min-test-tokens", "0", *extra]
    (fp / "ref_meta.parquet").unlink()
    with pytest.raises(SystemExit) as e:
        ba.main(argv())
    assert "ref_meta.parquet" in str(e.value.code) and not out.exists()
    pd.DataFrame(dict(ref_id=[0, 1, 2], source="PiJAMA", piece_id=["1", "2", "3"],
                      transcription="kong")).to_parquet(fp / "ref_meta.parquet")
    with pytest.raises(SystemExit) as e:
        ba.main(argv())
    msg = str(e.value.code)
    assert "JTD" in msg and "--jtd-notes" in msg and "--no-jtd" in msg and not out.exists()
    assert ba.main(argv("--no-jtd")) == 0 and (out / "DONE").exists()


def test_build_exits_1_on_small_heldout(synth, tok, tmp_path, monkeypatch):
    import jazzloop.guard as guard
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    out = tmp_path / "aria"
    assert _build(synth, tok, out, tmp_path / "results") == 1  # default min_test_tokens = 5M
    assert (out / "HELDOUT_SMALL").exists() and not (out / "DONE").exists()
    assert "--heldout-frac 0.01" in (out / "HELDOUT_SMALL").read_text()


def _heldout_store(tok, d: Path):
    """Train: 4 tunes. Held-out: exact copy of train 0, another performance of train 1, 8 new tunes."""
    def enc(n):
        return np.concatenate([[tok.bos], tok.encode(tok.snap(quantize(n))), [tok.eos]]).astype(np.uint16)

    train = [_melody(400, s) for s in (101, 102, 103, 104)]
    held = [train[0].copy(), _melody(400, 102, alter=0.25, rubato=0.1)] + [_melody(300, 200 + s) for s in range(8)]
    fids = _find_ids(lambda f: True, len(train) + len(held), start=5000)
    rows, ids = [], []
    for i, n in enumerate(train + held):
        x = enc(n)
        ids.append(x)
        rows.append(dict(file_id=fids[i], seg=0, genre=["jazz", "pop"][i % 2], n_tokens=len(x),
                         split="train" if i < len(train) else "heldout", group=fids[i]))
    rows[-1]["split"] = "heldout_leak"  # last new tune: a held-out file that leaks to PiJAMA/JTD
    TokenStore.write(d, ids, pd.DataFrame(rows))
    return fids, len(train)


def test_finalize_heldout(tmp_path, tok):
    d = tmp_path / "store"
    fids, nt = _heldout_store(tok, d)
    tok_path = _tok_json(tok, tmp_path)
    res = aria.finalize_heldout(d, workers=2, val_tokens=3000, min_test_tokens=1000, tokenizer=tok_path)
    assert res["heldout_small"] is False and not (d / "HELDOUT_SMALL").exists()
    p = TokenStore(d).pieces
    assert p["split"].iloc[:nt].eq("train").all() and p["heldout_score"].iloc[:nt].isna().all()
    assert p["split"].iloc[nt] == "heldout_dup" and p["heldout_score"].iloc[nt] >= 0.99
    other = p.iloc[nt + 1]
    assert 0.08 <= other["heldout_score"] < 0.5 and other["split"] in ("aria_val", "aria_test")
    assert p["split"].iloc[-1] == "heldout_leak" and pd.isna(p["heldout_score"].iloc[-1])
    rest = p.iloc[nt + 2:-1]
    assert (rest["heldout_score"] < 0.08).all()
    val, test = p[p["split"] == "aria_val"], p[p["split"] == "aria_test"]
    assert val["n_tokens"].sum() >= 3000 and len(test) > 0
    assert set(val["file_id"]).isdisjoint(test["file_id"])
    assert len(val) + len(test) + 2 == len(p) - nt
    # aria_val = the first files by sha1(file_id)
    order = sorted(set(val["file_id"]) | set(test["file_id"]), key=lambda f: hashlib.sha1(f.encode()).hexdigest())
    assert set(order[:len(val)]) == set(val["file_id"])
    by_file = val.groupby("file_id")["n_tokens"].sum()
    assert by_file.sum() - by_file[order[len(val) - 1]] < 3000  # stops as soon as val_tokens is reached
    assert res["counts"]["aria_val"]["tokens"] == int(val["n_tokens"].sum())
    assert res["counts"]["heldout_dup"]["rows"] == 1
    assert res["dup_frac_by_genre"] == {"jazz": pytest.approx(1 / 5), "pop": 0.0}
    assert sum(res["hist"]["counts"]) == len(p) - nt - 1
    assert res["counts"]["heldout_leak"]["rows"] == 1
    assert res["test_below_008"]["rows"] == int((test["heldout_score"] < 0.08).sum())
    # tiny aria_test -> HELDOUT_SMALL, flagged in the return value; rerunning is idempotent otherwise
    res2 = aria.finalize_heldout(d, workers=2, val_tokens=3000, min_test_tokens=10**9, tokenizer=tok_path)
    assert res2["heldout_small"] is True and (d / "HELDOUT_SMALL").exists()
    p2 = TokenStore(d).pieces
    pd.testing.assert_series_equal(p2["split"], p["split"])
    assert aria.finalize_heldout(d, workers=2, val_tokens=3000, min_test_tokens=1000,
                                 tokenizer=tok_path)["heldout_small"] is False
    assert not (d / "HELDOUT_SMALL").exists()


def test_qnote_to_note():
    q = np.zeros(2, dtype=[("onset", "<i4"), ("dur", "<i4"), ("pitch", "u1"), ("vel", "u1")])
    q["onset"], q["dur"], q["pitch"], q["vel"] = [0, 7], [3, 600], [60, 61], [40, 80]
    n = aria.qnote_to_note(q)
    assert n.dtype == np.dtype(NOTE_DTYPE)
    assert n["onset_ms"].tolist() == [0, 70] and n["dur_ms"].tolist() == [30, 6000]
    assert n["pitch"].tolist() == [60, 61] and n["vel"].tolist() == [40, 80]


def test_report_data(tmp_path, tok, monkeypatch):
    import jazzloop.guard as guard
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    d = tmp_path / "aria"
    fids, nt = _heldout_store(tok, d)
    st = TokenStore(d)
    p = st.pieces.copy()
    n = len(p)
    p["performer"] = p["composer"] = None
    p["audio_score"] = 0.95
    p["n_notes"] = 300
    p["seconds"] = 60.0
    p["leak_main"] = [0.5, 0.05, 0.0, 0.0] + [0.0] * (n - 4)
    p["leak_novote"] = [0.6, 0.0, 0.07, 0.2] + [0.0] * (n - 4)
    p["leak_ref"] = [0, 1, -1, 2] + [-1] * (n - 4)
    p["in_pool"] = (p["split"] == "train") & (p["leak_main"] < 0.08) & (p["leak_novote"] < 0.10)
    sc = np.full(n, np.nan)
    sc[nt:-1] = [0.9, 0.35, 0.01, 0.02, 0.0, 0.1, 0.0, 0.0, 0.03]
    p["heldout_score"] = sc
    p.loc[nt:, "split"] = ["heldout_dup"] + ["aria_val"] * 3 + ["aria_test"] * 5 + ["heldout_leak"]
    p.loc[n - 1, "leak_main"] = 0.3
    p.to_parquet(d / "pieces.parquet", index=False)
    rd = _load_script("report_data")
    rc = rd.main(["--aria", str(d), "--fingerprint", str(tmp_path / "nofp"), "--corpus", str(tmp_path / "nocorpus"),
                  "--tokenizer", str(_tok_json(tok, tmp_path)), "--results", str(tmp_path / "results")])
    assert rc == 0
    leak = (tmp_path / "results" / "leakage.md").read_text()
    stats = (tmp_path / "results" / "corpus_stats.md").read_text()
    assert "0,04–0,08" in leak and "heldout_score" in leak
    assert "AVISO" in leak and "se mantiene en 0,5" in leak  # 1 of 10 held-out in [0.3, 0.5) > 2 %
    assert "< 0,08" in leak
    assert "heldout_leak (held-out con fuga, fuera de val/test): 1 segmentos" in leak
    assert "P-all" in stats and str(int(p.loc[p["in_pool"], "n_tokens"].sum())) in stats.replace(".", "")


_DRIVER = '''
import importlib.util, sys, time


def run():
    spec = importlib.util.spec_from_file_location("build_aria", sys.argv[1])
    ba = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ba)
    mode, argv = sys.argv[2], sys.argv[3:]
    if mode == "disk":
        # tiny in-flight bound so the feeder thread is blocked on backpressure when the disk check aborts
        ba.CHUNKSIZE, ba.DISK_CHECK_EVERY = 1, 1
        calls = [0]

        def efs(*a, **k):
            calls[0] += 1
            if calls[0] >= 2:
                time.sleep(2.5)  # let the feeder thread park in its backpressure wait first
                raise SystemExit("not enough disk space (test)")
        ba.ensure_free_space = efs
        return ba.main(argv)
    import crashy
    # one member per chunk: both workers get members, so a later bad member also leaves a marker behind
    ba.CHUNKSIZE = 1
    return ba.main(argv, initializer=crashy.init)


if __name__ == "__main__":  # spawned workers re-import this module
    sys.exit(run())
'''

_CRASHY = '''
import os, time
from jazzloop import aria

def init(*args):
    time.sleep(float(os.environ.get("SLOW_INIT", "0")))  # slow startup must not count against --timeout
    aria.init_worker(*args)
    real = aria.read_midi
    def read_midi(data, **kw):
        if data == b"BOOM":
            if os.environ["CRASH_MODE"] == "exit":
                os._exit(1)
            time.sleep(3600)
        return real(data, **kw)
    aria.read_midi = read_midi
'''


def _run_driver(tmp_path, mode, argv, env_extra=None, timeout=120):
    import os
    import subprocess
    import sys
    (tmp_path / "driver.py").write_text(_DRIVER)
    (tmp_path / "crashy.py").write_text(_CRASHY)
    env = {**os.environ, "PYTHONPATH": str(tmp_path), **(env_extra or {})}
    return subprocess.run([sys.executable, str(tmp_path / "driver.py"), str(ROOT / "scripts" / "build_aria.py"), mode,
                           *argv], capture_output=True, text=True, timeout=timeout, env=env, cwd=tmp_path)


def _argv(synth, tok, out, results, tar, extra=()):
    return ["--tar", str(tar), "--out", str(out), "--fingerprint", str(synth["dir"] / "fp"),
            "--tokenizer", str(_tok_json(tok, synth["dir"])), "--results", str(results), "--min-free-gb", "0",
            "--val-tokens", "1", "--min-test-tokens", "0", *extra]


def test_disk_abort_mid_stream_does_not_hang(synth, tok, tmp_path):
    r = _run_driver(tmp_path, "disk", _argv(synth, tok, tmp_path / "aria", tmp_path / "res", synth["tar"],
                                             ["--workers", "1"]), timeout=60)
    assert r.returncode != 0 and "not enough disk space (test)" in r.stderr
    assert not (tmp_path / "aria" / "DONE").exists()


@pytest.mark.parametrize("crash_mode", ["exit", "hang"])
def test_worker_crash_or_hang_aborts_naming_member(synth, tok, tmp_path, crash_mode):
    out = tmp_path / "aria"
    stuck = out / "stuck_members.txt"
    base = _argv(synth, tok, out, tmp_path / "res", synth["tar_bad"],
                 ["--workers", "2", "--timeout", "4", "--startup-timeout", "8"])
    env = {"CRASH_MODE": crash_mode}
    bad1, bad2 = synth["bad_members"]
    r = _run_driver(tmp_path, "crash", base, env)
    assert r.returncode != 0 and bad1 in r.stderr and bad2 not in r.stderr and "--skip" in r.stderr
    # both bad members left a marker (one per worker); only the oldest unconsumed one is the stuck member
    assert stuck.read_text().split() == [bad1]
    assert not (out / "DONE").exists()
    # documented recovery, verbatim: --skip <out>/stuck_members.txt; the list accumulates across reruns
    r = _run_driver(tmp_path, "crash", base + ["--skip", str(stuck)], env)
    assert r.returncode != 0 and bad2 in r.stderr
    assert stuck.read_text().split() == sorted([bad1, bad2])
    r = _run_driver(tmp_path, "crash", base + ["--skip", str(stuck)], env)
    assert r.returncode == 0, r.stderr
    assert (out / "DONE").exists() and len(TokenStore(out).pieces) == 3
    sk = pd.read_csv(out / "skipped.csv")
    assert sorted(sk["name"]) == sorted([bad1, bad2]) and set(sk["reason"]) == {"deny-list (--skip)"}


def test_timeout_does_not_count_startup(synth, tok, tmp_path):
    (tmp_path / "skip.txt").write_text("\n".join(synth["bad_members"]) + "\n")
    env = {"CRASH_MODE": "exit", "SLOW_INIT": "5"}  # 5 s of worker startup > --timeout 2

    def argv(out, startup):
        return _argv(synth, tok, out, tmp_path / "res", synth["tar_bad"],
                     ["--workers", "2", "--timeout", "2", "--startup-timeout", startup,
                      "--skip", str(tmp_path / "skip.txt")])

    r = _run_driver(tmp_path, "crash", argv(tmp_path / "a", "30"), env)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a" / "DONE").exists()
    r = _run_driver(tmp_path, "crash", argv(tmp_path / "b", "0"), env)
    assert r.returncode != 0 and "no result for 2 s" in r.stderr  # without the allowance it aborts
