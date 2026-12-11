"""Evaluate a run's checkpoint on one split: per-piece NLL (bpn and its decomposition by token type).

usage: evaluate.py --run runs/X [--ckpt best|final] --split val|train_subset|test|test_title_disjoint|jtd_eval|
                   aria_val|aria_test [--r 1,2,4] [--per-token] [--ngram] [--data data/corpus]
                   [--micro-bs 8] [--seq-len 2048] [--stride 1024]

The split's ids come from its store (and its test guard) before the checkpoint is loaded or any directory is
created: a test split before the preregistration exits 1 and writes nothing. PiJAMA serves val, train_subset
(``fixed_subset(store, "train", 2_000_000)``), test and test_title_disjoint; JTD serves jtd_eval; Aria serves
aria_val and aria_test. Never passes model_free=True.

Writes runs/X/eval/<split>.parquet + .json for a GPT and <split>_r<r>.parquet + .json for each r of a looped
model (P21), plus <...>_tokens.parquet with --per-token. --ngram also writes the floors fitted on PiJAMA-train:
<split>_unigram.* and <split>_kn4.*.

Checkpoint (<run>/<ckpt>.pt; default best.pt, else final.pt): a dict with ``model`` (state dict) and
``model_cfg`` (``dataclasses.asdict(ModelConfig)``). A run marked DIVERGED or SPIKE exits 1 and names its
``resolve_run`` replacement (<run>_lr2, P27).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from jazzloop.corpus import TokenStore
from jazzloop.data import fixed_subset
from jazzloop.evaluate import aggregate, evaluate_pieces, summarize
from jazzloop.model import load_checkpoint
from jazzloop.ngram import KneserNey4, UnigramByType
from jazzloop.runs import FAILED_MARKS, resolve_run
from jazzloop.tokenizer import require_tok

SPLITS = {"val": "pijama", "train_subset": "pijama", "test": "pijama", "test_title_disjoint": "pijama",
          "jtd_eval": "jtd", "aria_val": "aria", "aria_test": "aria"}
TRAIN_SUBSET_TOKENS = 2_000_000


def store_dir(data: Path, source: str) -> Path:
    return data / "aria" if source == "aria" else data / source / "tokens"


def split_ids(store: TokenStore, split: str) -> np.ndarray:
    """Row positions of ``split``; runs the test guard (PermissionError)."""
    if split == "train_subset":
        return fixed_subset(store, "train", TRAIN_SUBSET_TOKENS)
    return store.ids(split)


def load_model(path: Path, device) -> torch.nn.Module:
    return load_checkpoint(path, device)


def _write(out: Path, stem: str, res, meta: dict) -> None:
    df, tk = res if isinstance(res, tuple) else (res, None)
    df.to_parquet(out / f"{stem}.parquet", index=False)
    if tk is not None:
        tk.to_parquet(out / f"{stem}_tokens.parquet", index=False)
    summ = {**meta, **summarize(df), "n_pieces": len(df), "n_notes": int(df["n_notes"].sum()),
            "n_tokens": int(df["n_tokens"].sum())}
    (out / f"{stem}.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(f"{stem}: bpn {summ['bpn']:.4f} ({summ['n_pieces']} pieces, {summ['n_notes']} notes)")


def _floor(lm, store, piece_ids, tok, per_token):
    R, A, T, B = [], [], [], []
    for j, pid in enumerate(piece_ids):
        x = np.asarray(store.get(int(pid))).astype(np.int64)
        if len(x) < 2:
            continue
        b = lm.bits(x)
        R.append(np.full(len(b), j, dtype=np.int64))
        A.append(np.arange(1, len(x), dtype=np.int64))
        T.append(x[1:])
        B.append(b)
    cat = (lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dtype=dt))
    return aggregate(store, piece_ids, tok, cat(R, np.int64), cat(A, np.int64), cat(T, np.int64),
                     cat(B, np.float64), per_token=per_token)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", choices=["best", "final"], default=None)
    ap.add_argument("--split", required=True, choices=sorted(SPLITS))
    ap.add_argument("--r", default="4", help="comma-separated depths (looped models only)")
    ap.add_argument("--per-token", action="store_true")
    ap.add_argument("--ngram", action="store_true")
    ap.add_argument("--data", default="data/corpus")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=1024)
    a = ap.parse_args(argv)
    data, run = Path(a.data), Path(a.run)
    failed = [m for m in FAILED_MARKS if (run / m).exists()]
    if failed:  # P27: a failed run is replaced by its restart
        target = resolve_run(run.name, run.parent)
        hint = (f"evaluate its restart instead: --run {target}" if target != run
                else f"its restart {run.parent / (run.name + '_lr2')} is not DONE yet")
        print(f"evaluate: {run} is marked {', '.join(failed)}; {hint}", file=sys.stderr)
        return 1

    store = TokenStore(store_dir(data, SPLITS[a.split]))
    try:
        ids = split_ids(store, a.split)  # the guard runs before anything is loaded or written
    except PermissionError as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 1
    tok = require_tok(a.tokenizer)

    ckpt = run / f"{a.ckpt}.pt" if a.ckpt else next((p for p in (run / "best.pt", run / "final.pt") if p.exists()),
                                                     run / "best.pt")
    if not ckpt.exists():
        print(f"evaluate: no checkpoint {ckpt}", file=sys.stderr)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(ckpt, device)
    out = run / "eval"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(run=str(run), ckpt=ckpt.name, split=a.split, stride=a.stride, seq_len=a.seq_len)
    rs = [None] if model.cfg.arch == "gpt" else [int(x) for x in a.r.split(",")]
    for r in rs:
        res = evaluate_pieces(model, store, ids, tok, r=r, stride=a.stride, micro_bs=a.micro_bs,
                              per_token=a.per_token, seq_len=a.seq_len)
        _write(out, a.split if r is None else f"{a.split}_r{r}", res, {**meta, "r": r})
    if a.ngram:
        train_store = TokenStore(store_dir(data, "pijama"))
        train = train_store.ids("train")
        pieces = [np.asarray(train_store.get(int(i))).astype(np.int64) for i in train]
        floors = {"unigram": UnigramByType(tok.type_of).fit(pieces), "kn4": KneserNey4(tok.vocab_size).fit(pieces)}
        for name, lm in floors.items():
            res = _floor(lm, store, ids, tok, per_token=False)
            _write(out, f"{a.split}_{name}", res, {**meta, "model": name, "fit_on": "pijama/train"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
