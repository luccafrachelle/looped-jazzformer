"""Calibrate both fingerprint configs on PiJAMA: Hawthorne vs Kong transcriptions of the same recording.

usage: calibrate_fingerprint.py midi_hawthorne.zip midi_kong.zip pijama.csv

Prints recall / false-positive tables (format of notes/research/artefactos/c3.txt), writes
results/fingerprint_calibration.txt and exits 1 if the acceptance thresholds are missed.
"""
import csv
import re
import statistics
import sys
import zipfile
from pathlib import Path

import numpy as np

from jazzloop.fingerprint import FP_MAIN, FP_NOVOTE, RefIndex, grams
from jazzloop.midi_io import read_midi

THRS = (0.03, 0.05, 0.08, 0.10, 0.15, 0.20)
# (config name, config, min recall at its threshold, max FP rate at its threshold)
CHECKS = {"main": (FP_MAIN, 0.97, 0.015), "novote": (FP_NOVOTE, 0.90, 0.02)}


def norm(t):
    t = t.lower()
    t = re.sub(r"\(.*?\)|\[.*?\]", " ", t)
    t = re.sub(r" - .*$", " ", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\b(no|live|take|version|remaster(ed)?|reprise)\b", " ", t)
    return " ".join(t.split())


def same_tune_artist(a, b):
    return a["artist"] == b["artist"] and (
        norm(a["title"]) == norm(b["title"]) or a["youtube_url"] == b["youtube_url"]
        or (a["acoust_id"] and a["acoust_id"] == b["acoust_id"]))


def read_pairs(hz, kz, rows):
    H, K = zipfile.ZipFile(hz), zipfile.ZipFile(kz)
    for r in rows:
        rel = r["midi_filepath"][len("data/"):]
        yield (read_midi(H.read(rel), fold_pedal=False),
               read_midi(K.read("midi_kong/" + rel[len("midi/"):]), fold_pedal=False))


def run_config(cfg, name, hnotes, knotes, rows):
    hs = [grams(n, n_gram=cfg["n_gram"], win_ms=cfg["win_ms"]) for n in hnotes]
    ks = [grams(n, n_gram=cfg["n_gram"], win_ms=cfg["win_ms"]) for n in knotes]
    index = RefIndex.build([(j, h, t) for j, (h, t) in enumerate(ks)], max_df=20)
    pos, neg_clean, neg_any, flagged = [], [], [], []
    for i, (h, t) in enumerate(hs):
        res = index.query(h, t, vote=cfg["vote"], min_score=0.0)
        sc = dict(res)
        pos.append(sc.get(i, 0.0))
        bc = bca = 0.0
        for j, c in res:
            if j == i:
                continue
            st = same_tune_artist(rows[i], rows[j])
            bca = max(bca, c)
            if not st:
                bc = max(bc, c)
            if c >= 0.1:
                flagged.append((round(c, 3), i, j, st))
        neg_clean.append(bc)
        neg_any.append(bca)
    q, qn, qa = (statistics.quantiles(x, n=k) for x, k in ((pos, 100), (neg_clean, 1000), (neg_any, 1000)))
    out = [f"N={cfg['n_gram']} mode=abs win={cfg['win_ms'] / 1000} vote={cfg['vote']}",
           f"  POS same recording (H vs K): median {statistics.median(pos):.3f} p1 {q[0]:.3f} p5 {q[4]:.3f} p10 {q[9]:.3f}",
           f"  NEG hardest per file, excluding same-artist-same-title/same-url/same-acoustid: median "
           f"{statistics.median(neg_clean):.4f} p99 {qn[989]:.3f} p99.9 {qn[998]:.3f} max {max(neg_clean):.3f}",
           f"  NEG hardest per file, any other recording: p99 {qa[989]:.3f} max {max(neg_any):.3f}"]
    n = len(pos)
    stats = {}
    for thr in THRS:
        fn = sum(p < thr for p in pos)
        fp = sum(c >= thr for c in neg_clean)
        stats[thr] = (1 - fn / n, fp / n)
        out.append(f"   thr {thr:.2f}: missed positives {fn}/{n} ({100 * fn / n:.1f}%); "
                   f"files with a clean negative >= thr {fp}/{n} ({100 * fp / n:.2f}%)")
    seen, k = set(), 0
    for c, i, j, st in sorted(flagged, reverse=True):
        key = tuple(sorted((i, j)))
        if key in seen or st:
            continue
        seen.add(key)
        k += 1
        if k > 8:
            break
        a, b = rows[i], rows[j]
        out.append(f'     clean-neg {c:.3f} [{a["artist"]} | {a["album"][:30]} | {a["title"][:30]}] '
                   f'<-> [{b["artist"]} | {b["album"][:30]} | {b["title"][:30]}]')
    return out, stats


def main(hz, kz, csvp):
    rows = list(csv.DictReader(open(csvp, newline="", encoding="utf-8")))
    hnotes, knotes = zip(*read_pairs(hz, kz, rows))
    lines, ok = [], True
    for name, (cfg, min_recall, max_fp) in CHECKS.items():
        out, stats = run_config(cfg, name, hnotes, knotes, rows)
        recall, fpr = stats[cfg["threshold"]]
        good = recall >= min_recall and fpr <= max_fp
        ok &= good
        out.append(f"  CHECK {name}: recall({cfg['threshold']}) {recall:.4f} (>= {min_recall}), "
                   f"FP {fpr:.4f} (<= {max_fp}): {'OK' if good else 'FAIL'}")
        lines += out
    text = "\n".join(lines)
    print(text)
    Path("results").mkdir(exist_ok=True)
    Path("results/fingerprint_calibration.txt").write_text(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))
