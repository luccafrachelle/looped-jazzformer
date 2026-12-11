import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_midi_bytes
from jazzloop.corpus import NoteStore, TokenStore
from jazzloop.fingerprint import FP_MAIN, RefIndex, grams
from jazzloop.guard import TEST_SPLITS, check_test_access
from jazzloop.notes import NOTE_DTYPE

ROOT = Path(__file__).resolve().parents[1]
TPS = 768  # ticks per second at tpq 384, 120 BPM


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _notes(k, seed=0):
    rng = np.random.default_rng(seed)
    n = np.empty(k, dtype=NOTE_DTYPE)
    n["onset_ms"] = np.sort(rng.integers(0, 60_000, k))
    n["dur_ms"] = rng.integers(10, 900, k)
    n["pitch"] = rng.integers(21, 109, k)
    n["vel"] = rng.integers(1, 128, k)
    return n


def _pieces(k):
    return pd.DataFrame(dict(piece_id=[str(i) for i in range(k)],
                             split=["train", "train", "val", "test", "test"][:k],
                             has_title_in_train=[True, True, True, True, False][:k],
                             group=[f"g{i}" for i in range(k)]))


def test_note_store_roundtrip(tmp_path):
    notes = [_notes(50, 0), _notes(1, 1), _notes(300, 2)]
    NoteStore.write(tmp_path / "ns", _pieces(3), notes)
    st = NoteStore(tmp_path / "ns")
    assert len(st) == 3 and list(st.pieces["piece_id"]) == ["0", "1", "2"]
    for i, n in enumerate(notes):
        g = st.get(i)
        assert g.dtype == np.dtype(NOTE_DTYPE)
        np.testing.assert_array_equal(g, n)


def test_note_store_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError):
        NoteStore.write(tmp_path / "ns", _pieces(3), [_notes(5)])


def test_token_store_roundtrip_and_offsets(tmp_path):
    rng = np.random.default_rng(0)
    ids = [rng.integers(0, 676, k).astype(np.uint16) for k in (7, 1, 4000)]
    TokenStore.write(tmp_path / "ts", ids, _pieces(3))
    st = TokenStore(tmp_path / "ts")
    assert st.lengths.tolist() == [7, 1, 4000]
    assert int(st.lengths.sum()) == st.n_tokens == 4008
    for i, x in enumerate(ids):
        g = st.get(i)
        assert g.dtype == np.uint16
        np.testing.assert_array_equal(g, x)
    # streaming writer produces the same store
    w = TokenStore.append_writer(tmp_path / "tw")
    for x, (_, row) in zip(ids, _pieces(3).iterrows()):
        w.add(x, row.to_dict())
    w.close()
    st2 = TokenStore(tmp_path / "tw")
    assert st2.lengths.tolist() == [7, 1, 4000]
    np.testing.assert_array_equal(st2.get(2), ids[2])
    pd.testing.assert_frame_equal(st2.pieces, st.pieces)


def _write_prereg(results, text=b"# prereg\ncommit abc\n"):
    results.mkdir(exist_ok=True)
    (results / "prereg.md").write_bytes(text)
    (results / "prereg.sha256").write_text(f"{hashlib.sha256(text).hexdigest()}  prereg.md\n")


def test_store_ids_guard(tmp_path, monkeypatch):
    import jazzloop.guard as guard
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    p = _pieces(5).assign(jtd_eval=[True, False, True, False, True])
    NoteStore.write(tmp_path / "ns", p, [_notes(3, i) for i in range(5)])
    TokenStore.write(tmp_path / "ts", [np.arange(3, dtype=np.uint16)] * 5, p)
    assert TEST_SPLITS == frozenset({"test", "test_title_disjoint", "aria_test", "jtd_eval"})
    for st in (NoteStore(tmp_path / "ns"), TokenStore(tmp_path / "ts")):
        for sp in ("test", "test_title_disjoint", "aria_test", "jtd_eval"):
            with pytest.raises(PermissionError, match="bloqueado hasta el preregistro"):
                st.ids(sp)
        assert st.ids("train").tolist() == [0, 1]
        assert st.ids("val").tolist() == [2]
        with pytest.raises(PermissionError):
            st.ids("all")
        assert st.ids("all", model_free=True).tolist() == [0, 1, 2, 3, 4]
        # model_free does not open the test splits themselves
        with pytest.raises(PermissionError):
            st.ids("test", model_free=True)
    _write_prereg(tmp_path / "results")
    st = NoteStore(tmp_path / "ns")
    assert st.ids("test").tolist() == [3, 4]
    assert st.ids("test_title_disjoint").tolist() == [4]
    assert st.ids("jtd_eval").tolist() == [0, 2, 4]
    assert TokenStore(tmp_path / "ts").ids("test").tolist() == [3, 4]
    (tmp_path / "results" / "prereg.md").write_bytes(b"# prereg\ncommit abd\n")  # tampered
    with pytest.raises(PermissionError):
        st.ids("test")
    (tmp_path / "results" / "prereg.md").unlink()
    with pytest.raises(PermissionError):
        st.ids("test")


def test_stray_prereg_in_cwd_does_not_unlock(tmp_path, monkeypatch):
    import jazzloop.guard as guard
    root_results = tmp_path / "root" / "results"
    root_results.mkdir(parents=True)  # the project root has no prereg
    monkeypatch.setattr(guard, "RESULTS_DIR", root_results)
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    _write_prereg(cwd / "results")  # self-consistent pair in the cwd
    monkeypatch.chdir(cwd)
    NoteStore.write(tmp_path / "ns", _pieces(5), [_notes(3, i) for i in range(5)])
    with pytest.raises(PermissionError):
        NoteStore(tmp_path / "ns").ids("test")
    with pytest.raises(PermissionError):
        check_test_access("test")


def test_default_results_dir_is_project_root():
    import jazzloop.guard as guard
    assert guard.RESULTS_DIR == ROOT / "results"


def test_unknown_split_raises(tmp_path):
    NoteStore.write(tmp_path / "ns", _pieces(3), [_notes(3, i) for i in range(3)])
    TokenStore.write(tmp_path / "ts", [np.arange(3, dtype=np.uint16)] * 3, _pieces(3))
    for st in (NoteStore(tmp_path / "ns"), TokenStore(tmp_path / "ts")):
        for bad in ("Train", "tset", "validation", ""):
            with pytest.raises(ValueError, match="unknown split"):
                st.ids(bad)


def test_writer_close_checks_row_count(tmp_path):
    w = TokenStore.append_writer(tmp_path / "tw")
    for k in (3, 4):
        w.add(np.arange(k, dtype=np.uint16), None)
    with pytest.raises(ValueError):
        w.close(_pieces(3))
    assert not (tmp_path / "tw" / "offsets.npy").exists()  # store stays unopenable
    with pytest.raises(ValueError):
        TokenStore.write(tmp_path / "ts", [np.arange(3, dtype=np.uint16)], _pieces(2))


def test_check_test_access_results_dir(tmp_path):
    check_test_access("train", results_dir=tmp_path / "nope")  # non-test split: no check
    with pytest.raises(PermissionError, match=r"^aria_test bloqueado hasta el preregistro \(results/prereg.md\)$"):
        check_test_access("aria_test", results_dir=tmp_path / "nope")
    _write_prereg(tmp_path / "r")
    check_test_access("aria_test", results_dir=tmp_path / "r")
    (tmp_path / "r" / "prereg.sha256").unlink()
    with pytest.raises(PermissionError):
        check_test_access("aria_test", results_dir=tmp_path / "r")


def test_manifest_checksum(tmp_path):
    dl = _load_script("download")
    f = tmp_path / "x.bin"
    f.write_bytes(b"hello jazz")
    md5 = hashlib.md5(b"hello jazz").hexdigest()
    sha = hashlib.sha256(b"hello jazz").hexdigest()
    assert dl.verify(f, md5) is True
    assert dl.verify(f, "0" * 32) is False
    assert dl.verify(f, sha, algo="sha256") is True
    assert dl.verify(f, md5.upper()) is True
    dl.record(tmp_path / "MANIFEST.json", "pijama/x.bin", dict(source="pijama", md5=md5, verified=True))
    dl.record(tmp_path / "MANIFEST.json", "jtd/y.zip", dict(source="jtd", verified=True))
    m = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert set(m) == {"pijama/x.bin", "jtd/y.zip"} and m["pijama/x.bin"]["md5"] == md5


def test_download_zenodo_offline(tmp_path, monkeypatch):
    """The Zenodo path verifies md5 against the API listing; network calls are monkeypatched."""
    dl = _load_script("download")
    payload = {"midi_kong.zip": b"K" * 100, "midi_hawthorne.zip": b"H" * 50}
    listing = {"files": [dict(key=k, size=len(v), checksum="md5:" + hashlib.md5(v).hexdigest(),
                              links=dict(self=f"https://zenodo.invalid/{k}/content")) for k, v in payload.items()]}
    monkeypatch.setattr(dl, "get_json", lambda url: listing)

    def fake_fetch(url, dest, expected_size=None):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload[url.split("/")[-2]])

    monkeypatch.setattr(dl, "fetch", fake_fetch)
    dl.download_zenodo(tmp_path / "raw", "pijama", dl.ZENODO_RECORD, ["midi_kong.zip", "midi_hawthorne.zip"])
    m = json.loads((tmp_path / "raw" / "MANIFEST.json").read_text())
    assert m["pijama/midi_kong.zip"]["verified"] is True
    assert m["pijama/midi_kong.zip"]["md5"] == hashlib.md5(payload["midi_kong.zip"]).hexdigest()
    listing["files"][0]["checksum"] = "md5:" + "0" * 32  # corrupt download is rejected and removed
    (tmp_path / "raw" / "pijama" / "midi_kong.zip").unlink()
    with pytest.raises(SystemExit):
        dl.download_zenodo(tmp_path / "raw", "pijama", dl.ZENODO_RECORD, ["midi_kong.zip"])
    assert not (tmp_path / "raw" / "pijama" / "midi_kong.zip").exists()


def test_download_pijama_csv_pins_default_branch_head(tmp_path, monkeypatch):
    """M4: the default commit is the repository's HEAD (default branch, whatever its name); --pijama-commit pins it."""
    dl = _load_script("download")
    urls, fetched = [], []
    monkeypatch.setattr(dl, "get_json", lambda url: urls.append(url) or {"sha": "abc123"})
    monkeypatch.setattr(dl, "_get_verified", lambda root, src, name, url, *a: fetched.append(url) or dict(url=url))
    dl.download_pijama_csv(tmp_path / "raw")
    assert urls == [f"https://api.github.com/repos/{dl.PIJAMA_REPO}/commits/HEAD"]
    assert fetched[-1].endswith(f"/{dl.PIJAMA_REPO}/abc123/pijama.csv")
    m = json.loads((tmp_path / "raw" / "MANIFEST.json").read_text())
    assert m["pijama/pijama.csv"]["commit"] == "abc123"
    dl.download_pijama_csv(tmp_path / "raw", "fff000")
    assert len(urls) == 1 and fetched[-1].endswith("/fff000/pijama.csv")


class _Resp(io.BytesIO):
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status


@pytest.mark.parametrize("case", ["complete", "complete_unknown_size", "oversized"])
def test_fetch_complete_part_416(tmp_path, monkeypatch, case):
    """T6b: a complete .part makes the Range request answer 416: finalize it if its size checks, else restart."""
    import urllib.error
    dl = _load_script("download")
    payload = b"0123456789" * 10
    calls = []

    def urlopen(req, timeout=None):
        rng = req.get_header("Range")
        calls.append(rng)
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            if start >= len(payload):
                raise urllib.error.HTTPError(req.full_url, 416, "Range Not Satisfiable", {}, None)
            return _Resp(payload[start:], 206)
        return _Resp(payload, 200)
    monkeypatch.setattr(dl.urllib.request, "urlopen", urlopen)
    dest = tmp_path / "x.zip"
    part = tmp_path / "x.zip.part"
    part.write_bytes(payload + (b"junk" if case == "oversized" else b""))
    dl.fetch("https://example.invalid/x.zip", dest, None if case == "complete_unknown_size" else len(payload))
    assert dest.read_bytes() == payload and not part.exists()
    assert calls[0] is not None
    assert calls[1:] == ([] if case == "complete" else [None])  # restart: one full request, no Range


def test_download_aria_uses_local_dir(tmp_path, monkeypatch):
    dl = _load_script("download")
    data = b"A" * 64
    calls = {}

    def fake_hf(repo_id, filename, repo_type, local_dir):
        calls.update(repo_id=repo_id, filename=filename, repo_type=repo_type, local_dir=Path(local_dir))
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return str(p)

    monkeypatch.setattr(dl, "hf_file_meta", lambda repo, fn: (len(data), hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(dl, "hf_hub_download", fake_hf)
    dl.download_aria(tmp_path / "raw", min_free_gb=0)
    assert calls["local_dir"] == tmp_path / "raw" / "aria" and calls["repo_type"] == "dataset"
    m = json.loads((tmp_path / "raw" / "MANIFEST.json").read_text())
    assert m["aria/" + dl.ARIA_FILE]["verified"] is True


# ---------- PiJAMA / JTD corpus ----------

def _melody(seed, k=120, step_s=0.15, start_s=0.0):
    rng = np.random.default_rng(seed)
    pitches = rng.integers(40, 90, k)
    return [(int((start_s + i * step_s) * TPS), int(0.1 * TPS), int(p), 80) for i, p in enumerate(pitches)]


def _pijama_fixture(tmp_path):
    """4 Kong MIDIs + pijama.csv + pijama_split.csv. Window [1, 10] s; piece 3 has every note outside it."""
    rows, splits, members = [], [], {}
    spec = [("0", "A", "a1", "train", _melody(0, start_s=0.0)),
            ("1", "A", "a2", "train", _melody(1, start_s=0.0)),
            ("2", "B", "b1", "test", _melody(2, start_s=0.0)),
            ("3", "B", "b2", "val", [(int(12 * TPS), 100, 60, 80), (int(13 * TPS), 100, 62, 80)])]
    for pid, artist, album, split, notes in spec:
        rel = f"midi/{artist}/{album}/{pid}.midi"
        members[f"midi_kong/{artist}/{album}/{pid}.midi"] = make_midi_bytes(notes)
        rows.append(dict(id=pid, artist=artist, album=album, title=f"t{pid}", midi_filepath=f"data/{rel}",
                         duration_sec="20", performance_start_sec="1.0", performance_end_sec="10.0"))
        splits.append(dict(piece_id=pid, artist=artist, album_key=f"{artist}|{album}", title_norm=f"t{pid}",
                           split=split, has_title_in_train=split == "train", split_recomputed=split))
    kz = tmp_path / "midi_kong.zip"
    with zipfile.ZipFile(kz, "w") as z:
        for k, v in members.items():
            z.writestr(k, v)
    pd.DataFrame(rows).to_csv(tmp_path / "pijama.csv", index=False)
    pd.DataFrame(splits).to_csv(tmp_path / "pijama_split.csv", index=False)
    return kz, tmp_path / "pijama.csv", tmp_path / "pijama_split.csv", spec


def test_build_pijama_trims_and_wraps(tmp_path, tok):
    bj = _load_script("build_jazz_corpus")
    kz, csvp, splitp, spec = _pijama_fixture(tmp_path)
    out = tmp_path / "pijama"
    bj.build_pijama(kz, csvp, splitp, out, tok, workers=0)
    ns, ts = NoteStore(out / "notes"), TokenStore(out / "tokens")
    p = ns.pieces
    assert p["piece_id"].tolist() == ["0", "1", "2"]
    pd.testing.assert_frame_equal(p, ts.pieces)
    assert (p["group"] == p["album_key"]).all()
    assert p["split"].tolist() == ["train", "train", "test"]
    for c in ("piece_id", "artist", "album_key", "title_norm", "split", "has_title_in_train", "seconds",
              "n_notes", "group", "t0_s"):
        assert c in p.columns
    for i in range(len(p)):
        n = ns.get(i)
        # melody onsets every 150 ms from 0 s: window [1, 10) keeps onsets 1.05 ... 9.9 s
        assert n["onset_ms"].min() == 0 and n["onset_ms"].max() <= 9000
        assert len(n) == p["n_notes"].iloc[i] == 60
        assert p["t0_s"].iloc[i] == pytest.approx(1.05, abs=0.002)
        ids = ts.get(i)
        assert ids[0] == tok.bos and ids[-1] == tok.eos
        from jazzloop.notes import quantize
        np.testing.assert_array_equal(ids[1:-1], tok.encode(tok.snap(quantize(n))))


def test_empty_piece_excluded(tmp_path, tok):
    bj = _load_script("build_jazz_corpus")
    kz, csvp, splitp, _ = _pijama_fixture(tmp_path)
    out = tmp_path / "pijama"
    bj.build_pijama(kz, csvp, splitp, out, tok, workers=0)
    ex = pd.read_csv(out / "excluded.csv", dtype=str)
    assert ex["piece_id"].tolist() == ["3"]
    assert "3" not in set(NoteStore(out / "notes").pieces["piece_id"])
    assert "3" not in set(TokenStore(out / "tokens").pieces["piece_id"])


def test_build_pijama_missing_window_keeps_whole_piece(tmp_path, tok, capsys):
    """M4: an empty or NaN performance_start/end cell means no trimming (window None), logged."""
    bj = _load_script("build_jazz_corpus")
    kz, csvp, splitp, spec = _pijama_fixture(tmp_path)
    meta = pd.read_csv(csvp, dtype=str, keep_default_na=False)
    meta.loc[0, "performance_start_sec"] = ""
    meta.loc[1, "performance_end_sec"] = "nan"
    meta.to_csv(csvp, index=False)
    out = tmp_path / "pijama"
    bj.build_pijama(kz, csvp, splitp, out, tok, workers=0)
    p = NoteStore(out / "notes").pieces.set_index("piece_id")
    assert p.loc["0", "n_notes"] == p.loc["1", "n_notes"] == 120  # untrimmed
    assert p.loc["0", "t0_s"] == pytest.approx(0.0, abs=0.002) and p.loc["2", "n_notes"] == 60
    err = capsys.readouterr().err
    assert "piece 0" in err and "piece 1" in err and "piece 2" not in err


def test_build_jtd_rejects_duplicate_basenames(tmp_path, tok):
    """T6a: pieces are keyed by the JTD directory basename; two directories with the same one are an error."""
    bj = _load_script("build_jazz_corpus")
    zp = tmp_path / "jtd.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for d in ("jazz-trio-database-v02/a/evansb-x", "jazz-trio-database-v02/b/evansb-x"):
            z.writestr(f"{d}/piano_midi.mid", make_midi_bytes(_melody(5)))
            z.writestr(f"{d}/metadata.json", "{}")
    with pytest.raises(SystemExit, match="evansb-x"):
        bj.build_jtd(zp, tmp_path / "fp", tmp_path / "split.csv", tmp_path / "jtd", tok, workers=0)
    assert not (tmp_path / "jtd").exists()


def _jtd_fixture(tmp_path, pijama_spec):
    """JTD piece 'p1' copies PiJAMA train piece 0 (Hawthorne/Kong), 'p2' copies PiJAMA test piece 2, 'p3' is new."""
    sources = {"barronk-x-1990-aa": ("Kenny Barron", pijama_spec[0][4]),
               "evansb-y-1961-bb": (None, pijama_spec[2][4]),
               "jarrettk-z-1983-cc": ("Keith Jarrett", _melody(99))}
    zp = tmp_path / "jtd.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for d, (pianist, mel) in sources.items():
            shifted = [(t + int(2.0 * TPS), du, p, v) for t, du, p, v in mel]  # first onset at 2.0 s
            z.writestr(f"jazz-trio-database-v02/{d}/piano_midi.mid", make_midi_bytes(shifted))
            meta = {"track_name": d, "bandleader": "Leader"}
            if pianist:
                meta["pianist"] = pianist
            z.writestr(f"jazz-trio-database-v02/{d}/metadata.json", json.dumps(meta))
            beats = pd.DataFrame(dict(beats=[2.5, 3.0, 3.5, 4.0, 4.5], piano=[2.5, np.nan, 3.5, 4.0, 4.5],
                                      bass=np.nan, drums=np.nan, metre_auto=[1, 2, 3, 4, 1]))
            z.writestr(f"jazz-trio-database-v02/{d}/beats.csv", beats.to_csv(index=False))
    # reference index over the PiJAMA melodies (raw MIDI time base, Kong + Hawthorne copies)
    from jazzloop.midi_io import read_midi
    refs, meta = [], []
    for rid, (pid, *_rest, mel) in enumerate([s for s in pijama_spec[:3] for _ in (0, 1)]):
        n = read_midi(make_midi_bytes(mel), fold_pedal=False)
        refs.append((rid, *grams(n, n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"])))
        meta.append(dict(ref_id=rid, source="PiJAMA", piece_id=pid, transcription="hawthorne" if rid % 2 == 0 else "kong"))
    fp = tmp_path / "fp"
    fp.mkdir()
    RefIndex.build(refs, max_df=20).save(fp / "ref_main.npz")
    pd.DataFrame(meta).to_parquet(fp / "ref_meta.parquet", index=False)
    return zp, fp


def test_build_jtd_downbeats_and_eval(tmp_path, tok, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bj = _load_script("build_jazz_corpus")
    kz, csvp, splitp, spec = _pijama_fixture(tmp_path)
    zp, fp = _jtd_fixture(tmp_path, spec)
    out = tmp_path / "jtd"
    bj.build_jtd(zp, fp, splitp, out, tok, workers=0)
    p = NoteStore(out / "notes").pieces
    assert p["piece_id"].tolist() == ["barronk-x-1990-aa", "evansb-y-1961-bb", "jarrettk-z-1983-cc"]
    assert p["group"].tolist() == ["Kenny Barron", "evansb", "Keith Jarrett"]
    assert p["jtd_eval"].tolist() == [False, True, True]  # test-split match does not count (P7)
    assert np.allclose(p["t0_s"], 2.0, atol=0.002)
    assert np.allclose(p["beat_start_s"], 0.5, atol=0.002) and np.allclose(p["beat_end_s"], 2.5, atol=0.002)
    db = pd.read_parquet(out / "downbeats.parquet")
    assert list(db.columns) == ["piece_id", "t_s"]
    d0 = db[db["piece_id"] == "barronk-x-1990-aa"]["t_s"].to_numpy()
    assert np.allclose(d0, [0.5, 2.5], atol=0.002)  # metre_auto == 1 rows, shifted by t0 (P8)
    pd.testing.assert_frame_equal(p, TokenStore(out / "tokens").pieces)
    # long-form notes for build_ref_index --jtd-notes
    lf = pd.read_parquet(out / "notes_long.parquet")
    assert list(lf.columns) == ["piece_id", "onset_ms", "dur_ms", "pitch", "vel"]
    assert (lf.groupby("piece_id").size() == p.set_index("piece_id")["n_notes"]).all()


def test_validate_tokenizer_passes_on_corpus(tmp_path, tok, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bj = _load_script("build_jazz_corpus")
    vt = _load_script("validate_tokenizer")
    kz, csvp, splitp, _ = _pijama_fixture(tmp_path)
    bj.build_pijama(kz, csvp, splitp, tmp_path / "corpus" / "pijama", tok, workers=0)
    rc = vt.run({"pijama": tmp_path / "corpus" / "pijama"}, tok, tmp_path / "results" / "tokenizer_validation.md")
    assert rc == 0
    md = (tmp_path / "results" / "tokenizer_validation.md").read_text()
    assert "pijama" in md and "tokens por nota" in md
    # a store whose tokens disagree with the notes fails
    ts_bin = tmp_path / "corpus" / "pijama" / "tokens" / "tokens.bin"
    b = np.fromfile(ts_bin, dtype=np.uint16)
    b[3] = tok.pad
    b.tofile(ts_bin)
    assert vt.run({"pijama": tmp_path / "corpus" / "pijama"}, tok, tmp_path / "results" / "tv2.md") == 1


def test_first_kept_onset_matches_clean():
    from jazzloop.corpus import first_kept_onset_ms
    from jazzloop.notes import clean
    rng = np.random.default_rng(3)
    for seed in range(20):
        n = _notes(200, seed)
        n["pitch"] = rng.integers(10, 120, len(n))  # some out of range
        n["dur_ms"][rng.random(len(n)) < 0.1] = 0
        w = (rng.uniform(0, 20), rng.uniform(25, 60))
        c, t0 = clean(n, w), first_kept_onset_ms(n, w)
        assert t0 is not None and t0 >= round(w[0] * 1000)
        orig = set(zip((n["onset_ms"]).tolist(), n["pitch"].tolist()))
        assert set(zip((c["onset_ms"] + t0).tolist(), c["pitch"].tolist())) <= orig
    assert first_kept_onset_ms(_notes(5), (100.0, 101.0)) is None


def test_onset_errors_are_rounding_errors(tok):
    vt = _load_script("validate_tokenizer")
    from jazzloop.notes import quantize
    n = _notes(500, 7)
    dec, _ = tok.decode(tok.encode(tok.snap(quantize(n))))
    e = vt.onset_errors_ms(n, dec)
    assert len(e) == len(n) and e.max() <= 5 and 1.5 < e.mean() < 3.5
