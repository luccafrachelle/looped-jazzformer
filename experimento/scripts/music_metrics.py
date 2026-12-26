"""Per-clip music metrics of a generated system vs the real continuations (PLAN §8.4).

usage: music_metrics.py --gen results/gen/<sys>/ --real data/prompts/test_prompts.npz [--out results/metrics]
                        [--tokenizer data/tokenizer/tsd10ms.json]

The prompt file's split goes through the test guard first (a test prompt file before the preregistration exits 1).
Generated clips come from <gen>/ids.npz (Task 13): each sample is cut at its first EOS and decoded together with its
prompt (``Tok.decode_split``), so the continuation's onsets are relative to the prompt's end, as in the .mid files.
Real clips are the prompt file's ``cont`` decoded the same way. Each clip gets ``clip_metrics(cont, prompt)`` plus
``chord_tone_ratio`` with chords estimated on the clip itself (exploratory).

<sys> is the --gen directory name (never "real", which names the real continuations: exit 1).
Writes <out>/<sys>.parquet and <out>/real.parquet (one row per clip; distributions as lists) and
<out>/<sys>_vs_real.csv: per metric, overlap area of the KDEs and Wasserstein distance / std(real). Scalar metrics
are compared across clips; distribution metrics (log_ioi, log_dur, top_intervals) on the values pooled over clips.
The last row, ``mean``, averages the OA and the Wasserstein column over the 15 §8.4 metrics only; chord_tone_ratio
is reported with ``exploratory`` = True and stays out of the mean (n_notes is not compared).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jazzloop.generate import truncate_eos
from jazzloop.guard import check_test_access
from jazzloop.music_metrics import chord_tone_ratio, clip_metrics, estimate_chords, overlap_area, wasserstein_norm
from jazzloop.tokenizer import require_tok

DIST_KEYS = ("log_ioi", "log_dur", "top_intervals")
# The PLAN §8.4 metrics (the keys of clip_metrics): only these enter the mean row.
METRIC_KEYS = ("notes_per_s", "polyphony", "pitch_mean", "pitch_std", "pitch_range", "pc_entropy_2s", "pc_entropy_8s",
               "log_ioi", "log_dur", "vel_mean", "vel_std", "top_intervals", "repetition_4gram", "hcdf_peaks_per_s",
               "tonal_consistency")
EXPLORATORY_KEYS = ("chord_tone_ratio",)  # estimated chords (§8.4, exploratory): reported, not averaged


def _row(tok, prompt_ids, cont_ids, **meta) -> dict:
    before, after, _, _ = tok.decode_split(np.concatenate([prompt_ids, cont_ids]), len(prompt_ids))
    m = clip_metrics(after, before)
    m["chord_tone_ratio"] = chord_tone_ratio(after, estimate_chords(after))
    return {**meta, "n_notes": int(len(after)), **m}


def compare(gen: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in METRIC_KEYS + EXPLORATORY_KEYS:
        if k in DIST_KEYS:
            x = np.concatenate([np.asarray(v, dtype=np.float64) for v in gen[k]] or [np.zeros(0)])
            y = np.concatenate([np.asarray(v, dtype=np.float64) for v in real[k]] or [np.zeros(0)])
        else:
            x, y = gen[k].to_numpy(dtype=np.float64), real[k].to_numpy(dtype=np.float64)
        rows.append(dict(metric=k, oa=overlap_area(x, y), wasserstein_norm=wasserstein_norm(x, y),
                         n_gen=int(np.isfinite(x).sum()), n_real=int(np.isfinite(y).sum()),
                         exploratory=k in EXPLORATORY_KEYS))
    t = pd.DataFrame(rows)
    core = t[~t["exploratory"]]
    mean = dict(metric="mean", oa=float(np.nanmean(core["oa"])),
                wasserstein_norm=float(np.nanmean(core["wasserstein_norm"])), n_gen=int(len(gen)), n_real=int(len(real)),
                exploratory=False)
    return pd.concat([t, pd.DataFrame([mean])], ignore_index=True)


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for k in DIST_KEYS:
        df[k] = [np.asarray(v).tolist() for v in df[k]]
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--out", default="results/metrics")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    a = ap.parse_args(argv)
    z = np.load(a.real)
    try:
        check_test_access(str(z["split"]))
    except PermissionError as e:
        print(f"music_metrics: {e}", file=sys.stderr)
        return 1
    tok = require_tok(a.tokenizer)
    gen_dir = Path(a.gen)
    if gen_dir.resolve().name == "real":
        print("music_metrics: the system is named after the --gen directory and \"real\" is taken by the real "
              "continuations; rename it (results/gen/<G8|G20|L4|Lr_r1|Lr_r4|Lr_rstar>)", file=sys.stderr)
        return 1
    g = np.load(gen_dir / "ids.npz")
    if not np.array_equal(g["piece_id"], z["piece_id"]):
        print("music_metrics: the generation's prompts are not this prompt file's", file=sys.stderr)
        return 1
    prompts = z["prompts"].astype(np.int64)
    real = _frame([_row(tok, prompts[i], z["cont"][i].astype(np.int64), system="real", prompt=i, sample=0,
                        piece_id=int(z["piece_id"][i])) for i in range(len(prompts))])
    sys_name = gen_dir.name
    ids = g["ids"]
    gen = _frame([_row(tok, prompts[i], truncate_eos(ids[i, s].astype(np.int64), tok.eos)[0], system=sys_name,
                       prompt=i, sample=s, piece_id=int(z["piece_id"][i]))
                  for i in range(ids.shape[0]) for s in range(ids.shape[1])])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen.to_parquet(out / f"{sys_name}.parquet", index=False)
    real.to_parquet(out / "real.parquet", index=False)
    table = compare(gen, real)
    table.to_csv(out / f"{sys_name}_vs_real.csv", index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
