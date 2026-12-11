"""Compute the album-disjoint PiJAMA split and compare it with the canonical one.

usage: make_splits.py midi_hawthorne.zip midi_kong.zip pijama.csv
         [--canonical notes/research/artefactos/pijama_album_disjoint_split.csv]
         [--out data/splits] [--report results/split_check.md]

Writes pijama_split.csv (piece_id, artist, album_key, title_norm, split, has_title_in_train, split_recomputed), MANIFEST.json
(sha256 of each split's id list) and split_check.md. If the recomputation differs from the canonical CSV,
the canonical split is used and the differences are listed.
"""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from jazzloop.fingerprint import FP_MAIN, RefIndex, grams
from jazzloop.midi_io import read_midi
from jazzloop.splits import (FP_THRESHOLD, album_disjoint_split, album_groups, duplicate_edges,
                             has_title_in_train, normalize_title)


def read_pijama_csv(path) -> pd.DataFrame:
    with open(path, newline="", encoding="utf-8") as f:
        return pd.DataFrame(list(csv.DictReader(f)), dtype=str)


def fingerprint_pairs(hz, kz, rows: pd.DataFrame):
    """(i, j, score): Hawthorne transcription of row i matches the Kong transcription of row j != i."""
    H, K = zipfile.ZipFile(hz), zipfile.ZipFile(kz)
    hs, kref = [], []
    for i, rel in enumerate(r[len("data/"):] for r in rows["midi_filepath"]):
        hs.append(grams(read_midi(H.read(rel), fold_pedal=False), n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"]))
        kref.append((i, *grams(read_midi(K.read("midi_kong/" + rel[len("midi/"):]), fold_pedal=False),
                              n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"])))
    idx = RefIndex.build(kref, max_df=20)
    pairs = []
    for i, (h, t) in enumerate(hs):
        for j, s in idx.query(h, t, vote=True, min_score=FP_THRESHOLD):
            if j != i:
                pairs.append((i, j, s))
    return pairs


def sha256_ids(ids) -> str:
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hawthorne_zip")
    ap.add_argument("kong_zip")
    ap.add_argument("pijama_csv")
    ap.add_argument("--canonical", default="notes/research/artefactos/pijama_album_disjoint_split.csv")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--report", default="results/split_check.md")
    a = ap.parse_args(argv)

    rows = read_pijama_csv(a.pijama_csv)
    edges = duplicate_edges(rows, fingerprint_pairs(a.hawthorne_zip, a.kong_zip, rows))
    groups = album_groups(rows, edges)
    mine = album_disjoint_split(rows, groups)

    canon = pd.read_csv(a.canonical, dtype=str).set_index("id")["album_disjoint_split"]
    canon = rows["id"].map(canon)
    if canon.isna().any():
        raise SystemExit("canonical CSV does not cover every PiJAMA id")
    diff = rows.loc[mine.to_numpy() != canon.to_numpy(), ["id", "artist", "album"]].assign(
        recomputed=mine[mine.to_numpy() != canon.to_numpy()], canonical=canon[mine.to_numpy() != canon.to_numpy()])
    split = pd.Series(canon.to_numpy(), index=rows.index)  # the canonical split always wins

    title_norm = rows["title"].map(normalize_title)
    has_title = has_title_in_train(split, title_norm)
    out = pd.DataFrame(dict(piece_id=rows["id"], artist=rows["artist"], album_key=groups.to_numpy(),
                            title_norm=title_norm, split=split, has_title_in_train=has_title,
                            split_recomputed=mine.to_numpy()))
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / "pijama_split.csv", index=False)
    manifest = {sp: dict(n=int((out["split"] == sp).sum()),
                         sha256=sha256_ids(out.loc[out["split"] == sp, "piece_id"])) for sp in ("train", "val", "test")}
    (od / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    te = out[out["split"] == "test"]
    shared_titles = te.loc[te["has_title_in_train"], "title_norm"].nunique()
    cross = sum(1 for i, j in edges if split.iloc[i] != split.iloc[j])
    lines = ["# PiJAMA split check", "",
             f"- pieces: {len(out)}; " + ", ".join(f"{sp}: {m['n']}" for sp, m in manifest.items()),
             f"- duplicate edges: {len(edges)}; crossing splits after grouping: {cross}",
             f"- test pieces whose normalized title also occurs in train: {int(te['has_title_in_train'].sum())} of {len(te)}"
             f" ({shared_titles} distinct titles)",
             f"- recomputed vs canonical: {'identical' if diff.empty else f'{len(diff)} pieces differ (canonical used)'}"]
    if not diff.empty:
        lines += ["", "| id | artist | album | recomputed | canonical |", "|---|---|---|---|---|"]
        lines += [f"| {r.id} | {r.artist} | {r.album} | {r.recomputed} | {r.canonical} |" for r in diff.itertuples()]
    rp = Path(a.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
