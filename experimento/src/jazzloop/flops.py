"""Parameter and FLOP accounting for compute-matched comparisons (PLAN §6.2, §6.4).

Formulas match ``notes/calc/rsampler.py``: layer forward 2*(12 d^2) + 2*T*d, adapter 2*(2 d^2),
head 2*d*V; training = forward + 2 x (forward of the part that carries gradient).
"""
import math

import numpy as np

from jazzloop.depth import DepthSampler
from jazzloop.model import ModelConfig


def param_counts(model) -> dict:
    """total / non_embedding (total minus the tied embedding) / adapter / unique_layers (blocks)."""
    from jazzloop.model import Block

    total = sum(p.numel() for p in model.parameters())
    emb = model.emb.weight.numel()
    adapter = sum(p.numel() for p in model.adapter.parameters()) if hasattr(model, "adapter") else 0
    unique = sum(isinstance(m, Block) for m in model.modules())
    return {"total": total, "non_embedding": total - emb, "adapter": adapter, "unique_layers": unique}


def pln_distribution(mean: float, sigma: float, cap: int, n: int = 2_000_000, seed: int = 0) -> dict[int, float]:
    """Monte-Carlo pmf of r = min(cap, 1 + Poisson(e^tau)), same law as ``DepthSampler``."""
    rng = np.random.default_rng(seed)
    mu = math.log(mean - 1) - sigma ** 2 / 2
    r = np.minimum(cap, 1 + rng.poisson(np.exp(rng.normal(mu, sigma, n))))
    vals, cnt = np.unique(r, return_counts=True)
    return {int(v): float(c) / n for v, c in zip(vals, cnt)}


def _layer(cfg: ModelConfig, T: int) -> float:
    d = cfg.d
    return 2 * (4 * d * d + 3 * d * cfg.d_ff) + 2 * T * d  # = 2*12 d^2 + 2 T d when d_ff = 8d/3


def _adapter(cfg: ModelConfig) -> float:
    return 2 * 2 * cfg.d ** 2


def _head(cfg: ModelConfig) -> float:
    return 2 * cfg.d * cfg.vocab


def infer_flops_per_token(cfg: ModelConfig, r: int | None = None, ctx: int = 2048) -> float:
    lay = _layer(cfg, ctx)
    if cfg.arch == "gpt":
        return cfg.n_layers * lay + _head(cfg)
    if r is None:
        r = cfg.r_fixed
    return (cfg.prelude + cfg.coda) * lay + r * (cfg.core * lay + _adapter(cfg)) + _head(cfg)


def train_flops_per_token(cfg: ModelConfig, r_dist: dict[int, float] | None = None) -> float:
    T = cfg.ctx
    if cfg.arch == "gpt":
        return 3 * infer_flops_per_token(cfg, ctx=T)
    if r_dist is None:
        if cfg.r_mode == "fixed":
            r_dist = {cfg.r_fixed: 1.0}
        else:
            r_dist = pln_distribution(cfg.r_mean, cfg.r_sigma, cfg.r_cap)
    lay = _layer(cfg, T)
    it = cfg.core * lay + _adapter(cfg)
    fixed = (cfg.prelude + cfg.coda) * lay + _head(cfg)
    total = 0.0
    for r, p in r_dist.items():
        fwd = fixed + r * it
        grad_part = fixed + min(r, cfg.bptt_max) * it
        total += p * (fwd + 2 * grad_part)
    return total
