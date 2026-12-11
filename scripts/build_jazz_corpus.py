"""Build the PiJAMA (Kong) and JTD note and token stores.

usage: build_jazz_corpus.py [--source pijama|jtd|both]
         [--kong data/raw/pijama/midi_kong.zip] [--pijama-csv data/raw/pijama/pijama.csv]
         [--splits data/splits/pijama_split.csv] [--jtd-zip data/raw/jtd/jazz-trio-database-v02.zip]
         [--fingerprint data/fingerprint] [--tokenizer data/tokenizer/tsd10ms.json]
         [--out data/corpus] [--workers 8]

Writes data/corpus/<source>/notes/ (NoteStore, clean notes in ms) and tokens/ (TokenStore,
BOS + encode(snap(quantize(notes))) + EOS), sharing row order, plus excluded.csv (pieces with < 2 notes or
unreadable). PiJAMA is trimmed to [performance_start_sec, performance_end_sec] (untrimmed, with a
message, where a cell is empty or not a number); group = album_key. JTD directory names must be unique.
JTD adds jtd_eval (no fingerprint match >= 0.08 with a PiJAMA-train Hawthorne/Kong reference), group =
pianist, beat_start_s/beat_end_s, downbeats.parquet (metre_auto == 1 rows of beats.csv, estimated, not
hand-annotated) and notes_long.parquet (input for build_ref_index.py --jtd-notes). Every time column is
shifted by the per-piece t0_s that clean() subtracted (P8). Zips are read in memory; MIDI parsing runs in
worker processes.
"""
import argparse
import csv
import io
import json
import math
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from jazzloop.corpus import NoteStore, TokenStore, clean_piece, ensure_free_space
from jazzloop.fingerprint import FP_MAIN, RefIndex, grams
from jazzloop.notes import quantize
from jazzloop.tokenizer import load_tok

MIN_NOTES = 2


def _parse_all(jobs, workers: int):
    """jobs: list of (bytes, window_s). Parsing happens in worker processes when ``workers`` > 0."""
    if workers <= 0:
        return [clean_piece(d, w) for d, w in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(clean_piece, [d for d, _ in jobs], [w for _, w in jobs], chunksize=8))


def _write_stores(out: Path, rows, parsed, tok, source: str):
    """Keep pieces with >= MIN_NOTES notes; write NoteStore + TokenStore in one loop; return kept frame + notes."""
    out.mkdir(parents=True, exist_ok=True)
    keep_rows, notes, ids, excluded = [], [], [], []
    for row, res in zip(rows, parsed):
        if "error" in res:
            excluded.append(dict(piece_id=row["piece_id"], source=source, reason=res["error"]))
            continue
        n = res["notes"]
        if len(n) < MIN_NOTES:
            excluded.append(dict(piece_id=row["piece_id"], source=source, reason=f"{len(n)} notes after cleaning"))
            continue
        body = tok.encode(tok.snap(quantize(n)))
        ids.append(np.concatenate([[tok.bos], body, [tok.eos]]).astype(np.uint16))
        notes.append(n)
        keep_rows.append({**row, "seconds": float((n["onset_ms"].astype(np.int64) + n["dur_ms"]).max()) / 1000.0,
                          "n_notes": len(n), "t0_s": res["t0_s"]})
    pieces = pd.DataFrame(keep_rows)
    pd.DataFrame(excluded, columns=["piece_id", "source", "reason"]).to_csv(out / "excluded.csv", index=False)
    return pieces, notes, ids


def _save(out: Path, pieces, notes, ids):
    NoteStore.write(out / "notes", pieces, notes)
    TokenStore.write(out / "tokens", ids, pieces)


def _window(r):
    """(start, end) seconds of the performance, or None (no trimming) if either cell is empty or not a number."""
    try:
        w = (float(r.performance_start_sec), float(r.performance_end_sec))
    except (TypeError, ValueError):
        w = None
    if w is None or not all(math.isfinite(x) for x in w):
        print(f"pijama: piece {r.id}: performance_start/end_sec {r.performance_start_sec!r}, "
              f"{r.performance_end_sec!r} not usable; kept untrimmed", file=sys.stderr)
        return None
    return w


def build_pijama(kong_zip, pijama_csv, split_csv, out, tok, workers: int = 8):
    out = Path(out)
    with open(pijama_csv, newline="", encoding="utf-8") as f:
        meta = pd.DataFrame(list(csv.DictReader(f)), dtype=str)
    sp = pd.read_csv(split_csv, dtype=str).set_index("piece_id")
    missing = set(meta["id"]) - set(sp.index)
    if missing:
        raise SystemExit(f"{len(missing)} PiJAMA ids missing from {split_csv}")
    K = zipfile.ZipFile(kong_zip)
    rows, jobs = [], []
    for r in meta.itertuples(index=False):
        rel = r.midi_filepath[len("data/"):]
        s = sp.loc[r.id]
        rows.append(dict(piece_id=r.id, artist=r.artist, album_key=s["album_key"], title_norm=s["title_norm"],
                         split=s["split"], has_title_in_train=s["has_title_in_train"] == "True",
                         group=s["album_key"]))
        jobs.append((K.read("midi_kong/" + rel[len("midi/"):]), _window(r)))
    pieces, notes, ids = _write_stores(out, rows, _parse_all(jobs, workers), tok, "pijama")
    _save(out, pieces, notes, ids)
    return pieces


def train_match_scores(notes, fp_dir, split_csv) -> np.ndarray:
    """Max FP_MAIN score of each note array against PiJAMA-train Hawthorne/Kong references (P7)."""
    fp_dir = Path(fp_dir)
    idx = RefIndex.load(fp_dir / "ref_main.npz")
    meta = pd.read_parquet(fp_dir / "ref_meta.parquet")
    sp = pd.read_csv(split_csv, dtype=str)
    train = set(sp.loc[sp["split"] == "train", "piece_id"])
    ok = meta[(meta["source"] == "PiJAMA") & meta["transcription"].isin(["hawthorne", "kong"])
              & meta["piece_id"].astype(str).isin(train)]
    allowed = set(ok["ref_id"].astype(int))
    out = np.zeros(len(notes))
    for i, n in enumerate(notes):
        h, t = grams(n, n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"])
        hits = [s for rid, s in idx.query(h, t, vote=FP_MAIN["vote"]) if rid in allowed]
        out[i] = max(hits, default=0.0)
    return out


def _pianist(meta: dict, piece_id: str) -> str:
    p = meta.get("pianist")
    if not p and isinstance(meta.get("musicians"), dict):
        p = meta["musicians"].get("pianist")
    return str(p) if p else piece_id.split("-", 1)[0]


def _beats(raw: bytes | None):
    """(beat times s, metre_auto) from beats.csv bytes; empty arrays if missing."""
    if raw is None:
        return np.empty(0), np.empty(0)
    df = pd.read_csv(io.BytesIO(raw))
    tcol = "beats" if "beats" in df.columns else df.columns[0]
    t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(dtype=float)
    m = (pd.to_numeric(df["metre_auto"], errors="coerce").to_numpy(dtype=float)
         if "metre_auto" in df.columns else np.full(len(df), np.nan))
    ok = np.isfinite(t)
    return t[ok], m[ok]


def build_jtd(jtd_zip, fp_dir, split_csv, out, tok, workers: int = 8):
    out = Path(out)
    Z = zipfile.ZipFile(jtd_zip)
    names = set(Z.namelist())
    dirs = sorted(str(PurePosixPath(n).parent) for n in names if PurePosixPath(n).name == "metadata.json")
    base = pd.Series([PurePosixPath(d).name for d in dirs], dtype=str)
    dup = sorted(set(base[base.duplicated()]))
    if dup:  # piece_id = basename keys by_id, the stores and notes_long.parquet
        raise SystemExit(f"{jtd_zip}: JTD directory names are not unique: {dup}")
    rows, jobs, beats = [], [], []
    for d in dirs:
        midi = f"{d}/piano_midi.mid"
        if midi not in names:
            continue
        pid = PurePosixPath(d).name
        meta = json.loads(Z.read(f"{d}/metadata.json"))
        pianist = _pianist(meta if isinstance(meta, dict) else {}, pid)
        rows.append(dict(piece_id=pid, pianist=pianist, group=pianist))
        jobs.append((Z.read(midi), None))
        beats.append(_beats(Z.read(f"{d}/beats.csv") if f"{d}/beats.csv" in names else None))
    parsed = _parse_all(jobs, workers)
    by_id = {r["piece_id"]: b for r, b in zip(rows, beats)}
    pieces, notes, ids = _write_stores(out, rows, parsed, tok, "jtd")
    scores = train_match_scores(notes, fp_dir, split_csv)
    pieces["jtd_train_score"] = scores
    pieces["jtd_eval"] = scores < FP_MAIN["threshold"]
    db, bs, be = [], [], []
    for pid, t0 in zip(pieces["piece_id"], pieces["t0_s"]):
        t, m = by_id[pid]
        bs.append(float(t.min()) - t0 if len(t) else np.nan)
        be.append(float(t.max()) - t0 if len(t) else np.nan)
        db.append(pd.DataFrame(dict(piece_id=pid, t_s=t[m == 1] - t0)))
    pieces["beat_start_s"], pieces["beat_end_s"] = bs, be
    _save(out, pieces, notes, ids)
    db = pd.concat(db, ignore_index=True) if db else pd.DataFrame(dict(piece_id=pd.Series(dtype=str), t_s=[]))
    db[["piece_id", "t_s"]].to_parquet(out / "downbeats.parquet", index=False)
    long = [pd.DataFrame({"piece_id": pid, **{f: n[f] for f in ("onset_ms", "dur_ms", "pitch", "vel")}})
            for pid, n in zip(pieces["piece_id"], notes)]
    pd.concat(long, ignore_index=True).to_parquet(out / "notes_long.parquet", index=False)
    return pieces


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["pijama", "jtd", "both"], default="both")
    ap.add_argument("--kong", default="data/raw/pijama/midi_kong.zip")
    ap.add_argument("--pijama-csv", default="data/raw/pijama/pijama.csv")
    ap.add_argument("--splits", default="data/splits/pijama_split.csv")
    ap.add_argument("--jtd-zip", default="data/raw/jtd/jazz-trio-database-v02.zip")
    ap.add_argument("--fingerprint", default="data/fingerprint")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    a = ap.parse_args(argv)
    ensure_free_space(a.out, a.min_free_gb)
    tok = load_tok(a.tokenizer)
    out = Path(a.out)
    if a.source in ("pijama", "both"):
        p = build_pijama(a.kong, a.pijama_csv, a.splits, out / "pijama", tok, a.workers)
        print(f"pijama: {len(p)} pieces, {int(p['n_notes'].sum())} notes -> {out / 'pijama'}")
    if a.source in ("jtd", "both"):
        p = build_jtd(a.jtd_zip, a.fingerprint, a.splits, out / "jtd", tok, a.workers)
        print(f"jtd: {len(p)} pieces, {int(p['jtd_eval'].sum())} jtd_eval -> {out / 'jtd'}")


if __name__ == "__main__":
    main()
