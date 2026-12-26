"""KV-cached sampling (top-p) for GPT and looped models, fixed depth or adaptive exit, PLAN §6.3/§8.3/§8.4."""
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch import Tensor, nn

from .model import alloc_caches


def sample_top_p(logits: Tensor, p: float, temperature: float, generator: torch.Generator) -> Tensor:
    """Nucleus sampling: logits (B, V) -> ids (B,). Keeps the smallest set of top tokens with mass >= p."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    sp, si = probs.sort(dim=-1, descending=True)
    keep = (sp.cumsum(-1) - sp) < p  # the top token is always kept
    sp = sp * keep
    pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=generator)
    return si.gather(-1, pick).squeeze(-1)


@torch.no_grad()
def _chunk(model, prompts: Tensor, n_new: int, temperature: float, top_p: float, r, exit_tau, r_max: int,
           gen: torch.Generator, amp) -> tuple[Tensor, Tensor | None, int]:
    B, P = prompts.shape
    looped = model.cfg.arch == "looped"
    dtype = torch.bfloat16 if prompts.device.type == "cuda" else None
    if exit_tau is not None:
        caches = alloc_caches(model, B, P + n_new, adaptive=True, r_max=r_max, dtype=dtype)
    else:
        caches = alloc_caches(model, B, P + n_new, r=r, dtype=dtype)
    out = torch.empty(B, n_new, dtype=torch.long, device=prompts.device)
    depths = []
    with amp:
        if exit_tau is not None:  # the prompt is also processed token by token with adaptive exits
            for t in range(P):
                logits, _ = model.step(prompts[:, t:t + 1], caches, None, exit_tau, r_max)
        elif looped:
            logits = model.prefill(prompts, caches, r)[:, -1]
        else:
            logits = model.prefill(prompts, caches)[:, -1]
        for n in range(n_new):
            out[:, n] = sample_top_p(logits, top_p, temperature, gen)
            if n == n_new - 1:
                break
            if looped:
                logits, d = model.step(out[:, n:n + 1], caches, r, exit_tau, r_max)
                depths.append(d)
            else:
                logits = model.step(out[:, n:n + 1], caches)
    d = torch.stack(depths, dim=1) if depths else None
    return out, d, caches.nbytes()


def generate(model: nn.Module, prompts: Tensor, n_new: int, temperature: float = 1.0, top_p: float = 0.95,
             r: int | None = None, exit_tau: float | None = None, seed: int = 0, max_batch: int = 32,
             r_max: int = 16) -> tuple[Tensor, dict]:
    """Sample ``n_new`` tokens after each prompt (N, P); returns (continuations (N, n_new), stats).

    Prompts are processed in chunks of <= ``max_batch`` (chunks of 1 with ``exit_tau``, P22); chunk k samples with
    a generator seeded ``seed + k``, so a call equals the chunk-by-chunk calls with those seeds. Caches are reserved
    only up to the depth used: ``r`` for a fixed-depth looped model, ``r_max`` in adaptive mode (Huginn's
    deepest-available policy). Runs under bf16 autocast on CUDA. ``r`` is ignored for a GPT.
    Stats: ``mean_exit_depth`` (over the sampled tokens' forward passes; None for a GPT), ``tokens_per_s``
    (generated tokens over wall time, prefill included), ``cache_bytes`` (largest chunk's reservation), ``n_chunks``.
    """
    model.eval()
    looped = model.cfg.arch == "looped"
    if not looped:
        r, exit_tau = None, None
    elif exit_tau is None and r is None:
        raise ValueError("a looped model needs r or exit_tau")
    if n_new < 1:
        raise ValueError(f"n_new must be >= 1, got {n_new}")
    dev = next(model.parameters()).device
    prompts = prompts.to(dev, torch.long)
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
    bs = 1 if exit_tau is not None else max_batch
    outs, depths, nbytes, n_chunks = [], [], 0, 0
    t0 = time.perf_counter()
    for k, a in enumerate(range(0, len(prompts), bs)):
        gen = torch.Generator(device=dev).manual_seed(seed + k)
        o, d, nb = _chunk(model, prompts[a:a + bs], n_new, temperature, top_p, r, exit_tau, r_max, gen, amp)
        outs.append(o)
        if d is not None:
            depths.append(d.flatten())
        nbytes, n_chunks = max(nbytes, nb), n_chunks + 1
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    out = torch.cat(outs)
    if not looped:
        mean_depth = None
    elif exit_tau is None:
        mean_depth = float(r)
    else:
        mean_depth = float(torch.cat(depths).float().mean()) if depths else float("nan")
    stats = {"mean_exit_depth": mean_depth, "tokens_per_s": out.numel() / max(elapsed, 1e-9),
             "cache_bytes": int(nbytes), "n_chunks": n_chunks, "seconds": elapsed}
    return out.cpu(), stats


def truncate_eos(ids, eos: int) -> tuple[np.ndarray, int | None, int]:
    """Cut a sampled continuation at its first EOS (exclusive): (kept ids, first EOS position or None, EOS count)."""
    ids = np.asarray(ids)
    hits = np.flatnonzero(ids == eos)
    if len(hits) == 0:
        return ids, None, 0
    return ids[:hits[0]], int(hits[0]), len(hits)
