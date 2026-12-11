"""Build generation prompts from PiJAMA (PLAN §8.4): N prompts of LEN tokens plus their real CONT-token continuation.

usage: make_prompts.py --split test|val [--n 100] [--len 512] [--cont 1536] [--seed 0]
                       [--data data/corpus] [--out data/prompts] [--tokenizer data/tokenizer/tsd10ms.json]

Piece ids come from ``store.ids(split)`` (the test guard: ``--split test`` needs the preregistration; without it
the script exits 1 and writes nothing). With ``default_rng(seed)``: N distinct pieces among those long enough, and in
each a uniform offset at a note boundary (a Pitch or TimeShift token preceded by a Duration token, so never 0) with
offset + LEN + CONT <= piece length.

Writes <out>/<split>_prompts.npz (prompts (N, LEN), cont (N, CONT), piece_id, offset, split) and
<out>/<split>_prompts.csv (prompt, piece_id, offset, group).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from jazzloop.corpus import TokenStore
from jazzloop.tokenizer import DUR, PITCH, TIME, Tok, build_tokenizer, load_tok


def boundaries(x: np.ndarray, tok: Tok, need: int) -> np.ndarray:
    """Offsets o >= 1 where x[o] is Pitch/TimeShift, x[o-1] is Duration and o + need <= len(x)."""
    t = tok.type_of[x.astype(np.int64)]
    o = np.arange(1, max(1, len(x) - need + 1))
    if len(o) == 0:
        return o
    return o[np.isin(t[o], (PITCH, TIME)) & (t[o - 1] == DUR)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["test", "val"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--len", type=int, default=512)
    ap.add_argument("--cont", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/corpus")
    ap.add_argument("--out", default="data/prompts")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    a = ap.parse_args(argv)

    store = TokenStore(Path(a.data) / "pijama" / "tokens")
    try:
        ids = store.ids(a.split)  # the guard runs before anything is written
    except PermissionError as e:
        print(f"make_prompts: {e}", file=sys.stderr)
        return 1
    tok = load_tok(a.tokenizer) if Path(a.tokenizer).exists() else Tok(build_tokenizer())
    need = a.len + a.cont
    cands = {int(i): b for i in ids if len(b := boundaries(np.asarray(store.get(int(i))), tok, need))}
    if len(cands) < a.n:
        print(f"make_prompts: only {len(cands)} {a.split} pieces fit {need} tokens, need {a.n}", file=sys.stderr)
        return 1
    rng = np.random.default_rng(a.seed)
    pool = np.array(sorted(cands))
    chosen = rng.choice(pool, size=a.n, replace=False)
    P, C, offs = [], [], []
    for pid in chosen.tolist():
        off = int(rng.choice(cands[pid]))
        x = np.asarray(store.get(pid)).astype(np.int64)
        P.append(x[off:off + a.len])
        C.append(x[off + a.len:off + need])
        offs.append(off)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{a.split}_prompts.npz", prompts=np.stack(P), cont=np.stack(C), piece_id=chosen.astype(np.int64),
             offset=np.array(offs, dtype=np.int64), split=np.array(a.split))
    group = store.pieces["group"].to_numpy()[chosen] if "group" in store.pieces else [""] * a.n
    pd.DataFrame({"prompt": np.arange(a.n), "piece_id": chosen, "offset": offs, "group": group}).to_csv(
        out / f"{a.split}_prompts.csv", index=False)
    print(f"make_prompts: {a.n} {a.split} prompts -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
