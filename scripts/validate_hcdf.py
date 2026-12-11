"""Phase 1, model-free: contrast validation of HCDF on JTD (PLAN §8.3).

usage: validate_hcdf.py [--data data/corpus/jtd] [--out results/hcdf_validation.json] [--n-shuffles 20]
                        [--n-boot 10000] [--seed 0] [--min-notes 50] [--min-downbeats 4]

Reads every JTD piece (``NoteStore.ids("all", model_free=True)``: no model is loaded, so it does not touch any
comparison between arms) from <data>/notes/, the downbeats from <data>/downbeats.parquet and the beat span
(beat_start_s, beat_end_s) and pianist (group) from the pieces table. Downbeats and span are already shifted by
each piece's t0 (P8), so they share the time base of the stored notes. The notes (ms) are quantized to QNOTE
before HCDF. Pieces with fewer than --min-notes notes, fewer than --min-downbeats downbeats or no beat span are
skipped (the critic's round-2 filter).

Writes results/hcdf_validation.json: ratio_real, ratio_shuffled, contrast, lo, hi, n_pieces, n_pianists, passes
(lo > 0), n_boot_dropped (bootstrap resamples with a nan/inf contrast, left out of the CI) and, as data only, ratio_ge_1_2 (the v2 criterion). Round-2 reference: 1.028 vs 0.952, contrast +0.076
[0.054; 0.100] over 29 pianists.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jazzloop import guard
from jazzloop.corpus import NoteStore
from jazzloop.music_metrics import hcdf_contrast
from jazzloop.notes import quantize

REFERENCE = {"ratio_real": 1.028, "ratio_shuffled": 0.952, "contrast": 0.076, "lo": 0.054, "hi": 0.100,
             "n_pianists": 29, "source": "critic round 2 (N2), 2,000 bootstrap resamples"}


def load_pieces(data, min_notes: int = 50, min_downbeats: int = 4):
    """(pieces for hcdf_contrast, number skipped)."""
    data = Path(data)
    store = NoteStore(data / "notes")
    db = pd.read_parquet(data / "downbeats.parquet")
    by_piece = {k: np.sort(g["t_s"].to_numpy(dtype=np.float64)) for k, g in db.groupby("piece_id")}
    p = store.pieces
    out, skipped = [], 0
    for i in store.ids("all", model_free=True).tolist():
        row = p.iloc[i]
        span = (float(row["beat_start_s"]), float(row["beat_end_s"]))
        downbeats = by_piece.get(row["piece_id"], np.zeros(0))
        n = store.get(i)
        if len(n) < min_notes or len(downbeats) < min_downbeats or not np.all(np.isfinite(span)):
            skipped += 1
            continue
        out.append((quantize(n), downbeats, span, str(row["group"])))
    return out, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/corpus/jtd")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-shuffles", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-notes", type=int, default=50)
    ap.add_argument("--min-downbeats", type=int, default=4)
    a = ap.parse_args(argv)
    pieces, skipped = load_pieces(a.data, a.min_notes, a.min_downbeats)
    if not pieces:
        print("validate_hcdf: no usable JTD piece", file=sys.stderr)
        return 1
    res = hcdf_contrast(pieces, n_shuffles=a.n_shuffles, n_boot=a.n_boot, seed=a.seed)
    res["ratio_ge_1_2"] = bool(res["ratio_real"] >= 1.2)
    res.update(n_skipped=int(skipped), criterion="lo > 0 (contrast real - mean of random pitch classes)",
               reference=REFERENCE)
    out = Path(a.out) if a.out else Path(guard.RESULTS_DIR) / "hcdf_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"validate_hcdf: real {res['ratio_real']:.3f} vs shuffled {res['ratio_shuffled']:.3f}, contrast "
          f"{res['contrast']:+.3f} [{res['lo']:.3f}; {res['hi']:.3f}] over {res['n_pianists']} pianists, "
          f"{res['n_pieces']} pieces -> passes={res['passes']} ({out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
