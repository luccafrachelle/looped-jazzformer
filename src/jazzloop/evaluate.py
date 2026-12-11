"""Piecewise and per-token NLL in bits (bpn = bits / scored Pitch targets), with the decomposition by token type.

Every frame keys pieces by ``piece_id`` = row position in the store (the value ``store.ids()`` returns, P11).
Targets are positions 1..L-1 of each piece's token sequence; ``abs_index`` is that position.
"""
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .corpus import TokenStore
from .data import collate_eval, eval_windows
from .tokenizer import DUR, PITCH, SPECIAL, TIME, VEL, Tok

LN2 = float(np.log(2.0))
TYPE_COLS = {TIME: "bits_time", PITCH: "bits_pitch", VEL: "bits_vel", DUR: "bits_dur", SPECIAL: "bits_special"}
PIECE_COLS = ["piece_id", "group", "bits_total", "bits_time", "bits_pitch", "bits_vel", "bits_dur", "bits_special",
              "n_tokens", "n_notes", "seconds"]
TOKEN_COLS = ["piece_id", "abs_index", "target", "bits"]


def piece_groups(store: TokenStore) -> np.ndarray:
    """Bootstrap group per store row: the ``group`` column (PiJAMA album_key, JTD pianist), else Aria's ``file_id``."""
    p = store.pieces
    col = "group" if "group" in p.columns else "file_id"
    return p[col].astype(str).to_numpy()


def aggregate(store: TokenStore, piece_ids, tok: Tok, rows: np.ndarray, abs_index: np.ndarray, targets: np.ndarray,
              bits: np.ndarray, per_token: bool = False):
    """Per-piece frame (PIECE_COLS) from flat per-target arrays; ``rows`` indexes into ``piece_ids``."""
    piece_ids = np.asarray(piece_ids, dtype=np.int64)
    n = len(piece_ids)
    types = tok.type_of[targets]
    out = {"piece_id": piece_ids, "group": piece_groups(store)[piece_ids] if n else np.empty(0, dtype=object),
           "bits_total": np.bincount(rows, weights=bits, minlength=n)}
    for k, col in TYPE_COLS.items():
        sel = types == k
        out[col] = np.bincount(rows[sel], weights=bits[sel], minlength=n)
    out["n_tokens"] = np.bincount(rows, minlength=n).astype(np.int64)
    out["n_notes"] = np.bincount(rows[types == PITCH], minlength=n).astype(np.int64)
    p = store.pieces
    out["seconds"] = (p["seconds"].to_numpy(dtype=np.float64)[piece_ids] if "seconds" in p.columns
                      else np.full(n, np.nan))
    df = pd.DataFrame(out, columns=PIECE_COLS)
    if not per_token:
        return df
    tk = pd.DataFrame({"piece_id": piece_ids[rows], "abs_index": abs_index.astype(np.int64),
                       "target": targets.astype(np.int64), "bits": bits}, columns=TOKEN_COLS)
    return df, tk


def _device(model) -> torch.device:
    p = next(iter(model.parameters()), None)
    return p.device if p is not None else torch.device("cpu")


@torch.no_grad()
def evaluate_pieces(model, store: TokenStore, piece_ids, tok: Tok, r=None, stride: int = 1024, micro_bs: int = 8,
                    per_token: bool = False, seq_len: int = 2048):
    """NLL of each piece with sliding windows of ``seq_len`` + 1 tokens, step ``stride`` (each target scored once).

    ``r=None`` calls ``model(ids)`` (GPT); otherwise ``model(ids, r)`` (LoopedLM). On CUDA it runs under bf16
    autocast (the logits come out fp32). Returns the per-piece frame, plus the per-token frame if ``per_token``.
    """
    piece_ids = np.asarray(piece_ids, dtype=np.int64)
    jobs = []  # (row in piece_ids, window start a, window, s)
    for j, pid in enumerate(piece_ids):
        seq = np.asarray(store.get(int(pid))).astype(np.int64)
        for k, (w, s) in enumerate(eval_windows(seq, seq_len=seq_len, stride=stride)):
            jobs.append((j, k * stride, w, s))
    was_training = model.training
    model.eval()
    dev = _device(model)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    R, A, T, B = [], [], [], []
    try:
        for i in range(0, len(jobs), micro_bs):
            chunk = jobs[i:i + micro_bs]
            ids, _, mask = collate_eval([(w, s) for _, _, w, s in chunk], pad=tok.pad, seq_len=seq_len)
            ids = ids.to(dev)
            with amp:
                logits = model(ids[:, :-1]) if r is None else model(ids[:, :-1], r)
            tgt = ids[:, 1:]
            nll = F.cross_entropy(logits.float().transpose(1, 2), tgt, reduction="none")
            bits = (nll.double() / LN2).cpu().numpy()
            m = mask.numpy()
            b_idx, t_idx = np.nonzero(m)
            starts = np.array([a for _, a, _, _ in chunk], dtype=np.int64)
            R.append(np.array([j for j, _, _, _ in chunk], dtype=np.int64)[b_idx])
            A.append(starts[b_idx] + t_idx + 1)
            T.append(tgt.cpu().numpy()[b_idx, t_idx])
            B.append(bits[b_idx, t_idx])
    finally:
        model.train(was_training)
    cat = (lambda xs, dt: np.concatenate(xs) if xs else np.empty(0, dtype=dt))
    return aggregate(store, piece_ids, tok, cat(R, np.int64), cat(A, np.int64), cat(T, np.int64),
                     cat(B, np.float64), per_token=per_token)


def summarize(df: pd.DataFrame) -> dict:
    """Micro-averages over pieces: bits per scored note (total and by type), nats per token, bits per second."""
    notes = float(df["n_notes"].sum())
    total = float(df["bits_total"].sum())
    out = {"bpn": total / notes}
    for k in ("time", "pitch", "vel", "dur"):
        out[f"bpn_{k}"] = float(df[f"bits_{k}"].sum()) / notes
    out["nats_per_token"] = total * LN2 / float(df["n_tokens"].sum())
    out["bits_per_second"] = total / float(df["seconds"].sum())
    return out
