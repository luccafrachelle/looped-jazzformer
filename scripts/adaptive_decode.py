"""Real adaptive decoding check of the exit depth (PLAN §8.3): lockstep e_t vs token-by-token adaptive exit.

usage: adaptive_decode.py --run runs/ft_Lr_s0 [--ckpt best|final] [--data data/corpus]
         [--tokenizer data/tokenizer/tsd10ms.json] [--n-windows 20] [--win-len 2048] [--r-max 16] [--seed 0]

Windows: the first ``--win-len`` tokens of ``--n-windows`` PiJAMA-test pieces (``store.ids("test")``, guarded),
drawn in ``default_rng(seed)`` order. For each window (batch 1):
- lockstep: one teacher-forced pass with ``readout="all"`` up to r_max: e_t(τ*) and bits at every fixed depth r;
- adaptive: token by token with KV caches, ``step(exit_tau=τ*)`` (each token exits at its own depth, later
  tokens attend to the deepest available K/V);
- fixed: token by token at r = round(mean adaptive depth), for the wall-clock comparison.
τ* comes from results/tau.json. Writes results/adaptive.json: Pearson/Spearman correlation of e_t (lockstep vs
adaptive), bpn and mean depth of the adaptive exit, the fixed-depth curve bpn(r) and its linear interpolation
at the adaptive mean depth (``bpn_fixed_same_mean``), and wall-clock seconds / tokens per second.
Never passes model_free=True.
"""
import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sps

from jazzloop import guard
from jazzloop.corpus import TokenStore
from jazzloop.exit_analysis import exit_depth
from jazzloop.model import alloc_caches, load_checkpoint
from jazzloop.tokenizer import PITCH, Tok, build_tokenizer, load_tok

LN2 = float(np.log(2.0))


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _lockstep(model, w: torch.Tensor, r_max: int, tau: float, amp):
    with amp:
        logits = model(w[None, :-1], r_max, readout="all")
    tgt = w[1:]
    lps = [F.log_softmax(lg[0].float(), dim=-1) for lg in logits]
    kl = torch.stack([(lps[i].exp() * (lps[i] - lps[i - 1])).sum(-1).clamp_min(0.0) for i in range(1, r_max)], 1)
    nll = torch.stack([-lp.gather(1, tgt[:, None])[:, 0] for lp in lps], 1)  # (T, r_max) nats
    return exit_depth(kl.cpu().numpy(), tau), nll.cpu().numpy() / LN2


@torch.no_grad()
def _token_by_token(model, w: torch.Tensor, amp, dev, r=None, tau=None, r_max=16):
    T = len(w) - 1
    dtype = torch.bfloat16 if dev.type == "cuda" else None
    caches = alloc_caches(model, 1, T, r=r, adaptive=tau is not None, r_max=r_max, dtype=dtype)
    bits, depth = np.empty(T), np.empty(T, dtype=np.int64)
    _sync(dev)
    t0 = time.perf_counter()
    for t in range(T):
        with amp:
            logits, d = model.step(w[t:t + 1][None], caches, r, tau, r_max)
        bits[t] = float(-F.log_softmax(logits[0].float(), -1)[w[t + 1]]) / LN2
        depth[t] = int(d[0])
    _sync(dev)
    return bits, depth, time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", choices=["best", "final"], default=None)
    ap.add_argument("--data", default="data/corpus")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--n-windows", type=int, default=20)
    ap.add_argument("--win-len", type=int, default=2048)
    ap.add_argument("--r-max", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    results, run = Path(guard.RESULTS_DIR), Path(a.run)
    store = TokenStore(Path(a.data) / "pijama" / "tokens")
    try:
        ids = store.ids("test")  # the guard runs before anything is loaded or written
    except PermissionError as e:
        print(f"adaptive_decode: {e}", file=sys.stderr)
        return 1
    try:
        tau = float(json.loads((results / "tau.json").read_text())["tau_star"])
    except (FileNotFoundError, KeyError) as e:
        print(f"adaptive_decode: missing results/tau.json ({e})", file=sys.stderr)
        return 1
    tok = load_tok(a.tokenizer) if Path(a.tokenizer).exists() else Tok(build_tokenizer())
    ids = ids[np.random.default_rng(a.seed).permutation(len(ids))]
    ids = [int(i) for i in ids if store.lengths[i] >= 2][:a.n_windows]
    ckpt = run / f"{a.ckpt}.pt" if a.ckpt else next((p for p in (run / "best.pt", run / "final.pt") if p.exists()),
                                                     run / "best.pt")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(ckpt, dev)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()

    windows = [torch.as_tensor(np.asarray(store.get(i)[:a.win_len]).astype(np.int64), device=dev) for i in ids]
    e_lock, e_ad, b_ad, b_fixed_curve, is_pitch = [], [], [], [], []
    sec_ad = 0.0
    for w in windows:
        el, bits_r = _lockstep(model, w, a.r_max, tau, amp)
        b, d, s = _token_by_token(model, w, amp, dev, tau=tau, r_max=a.r_max)
        e_lock.append(el)
        e_ad.append(d)
        b_ad.append(b)
        b_fixed_curve.append(bits_r)
        sec_ad += s
        is_pitch.append(tok.type_of[w[1:].cpu().numpy()] == PITCH)
    e_lock, e_ad, b_ad = np.concatenate(e_lock), np.concatenate(e_ad), np.concatenate(b_ad)
    bits_r, is_pitch = np.concatenate(b_fixed_curve), np.concatenate(is_pitch)
    notes = max(int(is_pitch.sum()), 1)
    mean_ad = float(e_ad.mean())
    curve = {r + 1: float(bits_r[:, r].sum() / notes) for r in range(a.r_max)}
    rs = np.arange(1, a.r_max + 1)
    same_mean = float(np.interp(mean_ad, rs, [curve[r] for r in rs]))

    r_fix = int(np.clip(round(mean_ad), 1, a.r_max))
    sec_fix, b_fix = 0.0, []
    for w in windows:
        b, _, s = _token_by_token(model, w, amp, dev, r=r_fix)
        sec_fix += s
        b_fix.append(b)
    n_tok = len(e_ad)
    const = e_lock.std() == 0 or e_ad.std() == 0
    out = dict(run=str(run), ckpt=ckpt.name, tau=tau, r_max=a.r_max, n_windows=len(windows), n_tokens=int(n_tok),
               n_notes=int(is_pitch.sum()), win_len=a.win_len,
               corr_pearson=None if const else float(np.corrcoef(e_lock, e_ad)[0, 1]),
               corr_spearman=None if const else float(sps.spearmanr(e_lock, e_ad).statistic),
               agreement=float((e_lock == e_ad).mean()),
               mean_depth_lockstep=float(e_lock.mean()), mean_depth_adaptive=mean_ad,
               bpn_lockstep_exit=float(bits_r[np.arange(n_tok), e_lock - 1].sum() / notes),
               bpn_adaptive=float(b_ad.sum() / notes), bpn_fixed=curve, bpn_fixed_same_mean=same_mean,
               r_fixed_timed=r_fix, bpn_fixed_timed=float(np.concatenate(b_fix).sum() / notes),
               seconds_adaptive=sec_ad, seconds_fixed=sec_fix, tok_per_s_adaptive=n_tok / max(sec_ad, 1e-9),
               tok_per_s_fixed=n_tok / max(sec_fix, 1e-9), device=dev.type)
    results.mkdir(parents=True, exist_ok=True)
    (results / "adaptive.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"adaptive_decode: corr {out['corr_pearson']}, bpn adaptive {out['bpn_adaptive']:.4f} at mean depth "
          f"{mean_ad:.2f} vs fixed {same_mean:.4f} -> {results / 'adaptive.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
