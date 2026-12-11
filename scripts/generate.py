"""Sample continuations of a prompt set with a run's checkpoint (PLAN §8.4); no torch.compile.

usage: generate.py --run runs/X --prompts data/prompts/<split>_prompts.npz [--r 4] [--exit-tau T] [--r-max 16]
                   [--samples 2] --out results/gen/<sys>/ [--ckpt best|final] [--n-new N] [--temperature 1.0]
                   [--top-p 0.95] [--seed 0] [--max-batch 32] [--tokenizer data/tokenizer/tsd10ms.json]

The prompt file's split is checked against the test guard before the checkpoint is loaded or anything is written
(a test prompt file before the preregistration exits 1). N_NEW defaults to the file's continuation length. Sample s
uses ``generate(..., seed=seed + 10_000 * s)``. ``--r`` is ignored for a GPT; with ``--exit-tau`` a looped model
exits adaptively (``--r`` ignored).

Writes <out>/p<prompt>_s<sample>.mid (the decoded continuation, 120 BPM, tpq 50), <out>/ids.npz (ids
(N, samples, N_NEW), piece_id, offset) and <out>/stats.json (settings, per-sample generate stats, grammar
violations per prompt and sample).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from jazzloop.generate import generate
from jazzloop.guard import check_test_access
from jazzloop.midi_io import write_midi
from jazzloop.model import load_checkpoint
from jazzloop.tokenizer import Tok, build_tokenizer, load_tok

SAMPLE_SEED_STRIDE = 10_000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", choices=["best", "final"], default=None)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--exit-tau", type=float, default=None)
    ap.add_argument("--r-max", type=int, default=16)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--n-new", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    a = ap.parse_args(argv)

    z = np.load(a.prompts)
    split = str(z["split"])
    try:
        check_test_access(split)
    except PermissionError as e:
        print(f"generate: {e}", file=sys.stderr)
        return 1
    run = Path(a.run)
    ckpt = run / f"{a.ckpt}.pt" if a.ckpt else next((p for p in (run / "best.pt", run / "final.pt") if p.exists()),
                                                     run / "best.pt")
    if not ckpt.exists():
        print(f"generate: no checkpoint {ckpt}", file=sys.stderr)
        return 1
    tok = load_tok(a.tokenizer) if Path(a.tokenizer).exists() else Tok(build_tokenizer())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(ckpt, device)
    looped = model.cfg.arch == "looped"
    prompts = torch.from_numpy(z["prompts"].astype(np.int64))
    n_new = a.n_new if a.n_new is not None else int(z["cont"].shape[1])
    r = a.r if looped and a.exit_tau is None else None
    tau = a.exit_tau if looped else None

    ids, per_sample = [], []
    for s in range(a.samples):
        o, st = generate(model, prompts, n_new, temperature=a.temperature, top_p=a.top_p, r=r, exit_tau=tau,
                         seed=a.seed + SAMPLE_SEED_STRIDE * s, max_batch=a.max_batch, r_max=a.r_max)
        ids.append(o.numpy())
        per_sample.append(st)
    ids = np.stack(ids, axis=1)  # (N, samples, n_new)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    viol = []
    for i in range(ids.shape[0]):
        row = []
        for s in range(ids.shape[1]):
            notes, v = tok.decode(ids[i, s])
            write_midi(notes, out / f"p{i:03d}_s{s}.mid")
            row.append(v)
        viol.append(row)
    np.savez(out / "ids.npz", ids=ids, piece_id=z["piece_id"], offset=z["offset"])
    depths = [st["mean_exit_depth"] for st in per_sample]
    stats = {"run": str(run), "ckpt": ckpt.name, "arch": model.cfg.arch, "prompts": str(a.prompts), "split": split,
             "r": r, "exit_tau": tau, "r_max": a.r_max if tau is not None else None, "samples": a.samples,
             "n_new": n_new, "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed,
             "max_batch": a.max_batch, "device": device,
             "mean_exit_depth": None if depths[0] is None else float(np.mean(depths)),
             "tokens_per_s": float(np.mean([st["tokens_per_s"] for st in per_sample])),
             "cache_bytes": max(st["cache_bytes"] for st in per_sample),
             "per_sample": per_sample, "violations": viol,
             "violation_rate": float(np.sum(viol) / ids.size)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"generate: {ids.shape[0]} prompts x {a.samples} samples -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
