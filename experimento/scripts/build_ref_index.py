"""Build the fingerprint reference indexes over PiJAMA (Hawthorne + Kong) and, optionally, JTD.

usage: build_ref_index.py midi_hawthorne.zip midi_kong.zip pijama.csv [--jtd-notes notes.parquet] [--out data/fingerprint]

Writes ref_main.npz, ref_novote.npz and ref_meta.parquet (ref_id, source, piece_id, transcription).
PiJAMA piece_id is the canonical CSV ``id``. ``--jtd-notes`` is a long-form parquet with columns
piece_id, onset_ms, dur_ms, pitch, vel (piece_id = the JTD key of data/corpus/jtd/pieces.parquet).
"""
import argparse
import csv
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from jazzloop.fingerprint import FP_MAIN, FP_NOVOTE, RefIndex, grams
from jazzloop.midi_io import read_midi
from jazzloop.notes import NOTE_DTYPE


def iter_refs(hz, kz, csvp, jtd_notes):
    rows = list(csv.DictReader(open(csvp, newline="", encoding="utf-8")))
    H, K = zipfile.ZipFile(hz), zipfile.ZipFile(kz)
    for r in rows:
        rel = r["midi_filepath"][len("data/"):]
        yield "PiJAMA", r["id"], "hawthorne", read_midi(H.read(rel), fold_pedal=False)
        yield "PiJAMA", r["id"], "kong", read_midi(K.read("midi_kong/" + rel[len("midi/"):]), fold_pedal=False)
    if jtd_notes:
        df = pd.read_parquet(jtd_notes)
        for pid, g in df.groupby("piece_id", sort=True):
            n = np.empty(len(g), dtype=NOTE_DTYPE)
            for f in NOTE_DTYPE:
                n[f[0]] = g[f[0]].to_numpy()
            yield "JTD", str(pid), "jtd", n[np.argsort(n["onset_ms"], kind="stable")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hawthorne_zip")
    ap.add_argument("kong_zip")
    ap.add_argument("pijama_csv")
    ap.add_argument("--jtd-notes")
    ap.add_argument("--out", default="data/fingerprint")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, main_refs, nov_refs = [], [], []
    for ref_id, (src, pid, tr, n) in enumerate(iter_refs(a.hawthorne_zip, a.kong_zip, a.pijama_csv, a.jtd_notes)):
        meta.append(dict(ref_id=ref_id, source=src, piece_id=pid, transcription=tr))
        main_refs.append((ref_id, *grams(n, n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"])))
        nov_refs.append((ref_id, *grams(n, n_gram=FP_NOVOTE["n_gram"], win_ms=FP_NOVOTE["win_ms"])))
    RefIndex.build(main_refs, max_df=20).save(out / "ref_main.npz")
    RefIndex.build(nov_refs, max_df=20).save(out / "ref_novote.npz")
    pd.DataFrame(meta).to_parquet(out / "ref_meta.parquet", index=False)
    print(f"{len(meta)} references -> {out}")


if __name__ == "__main__":
    main()
