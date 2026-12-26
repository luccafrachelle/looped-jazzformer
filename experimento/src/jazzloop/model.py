"""GPT baselines and the looped LM (prelude -> shared core x r -> coda), PLAN §6."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EPS = 1e-6
HEAD_DIM = 64
N_COS_PAIRS = 256


@dataclass
class ModelConfig:
    arch: Literal["gpt", "looped"]
    d: int = 768
    n_heads: int = 12
    d_ff: int = 2048
    vocab: int = 676
    ctx: int = 2048
    n_layers: int = 8  # GPT only
    prelude: int = 2
    core: int = 4
    coda: int = 2
    r_mode: Literal["fixed", "pln"] = "fixed"
    r_fixed: int = 4
    r_mean: float = 4.0
    r_sigma: float = 0.5
    r_cap: int = 12
    bptt_max: int = 8
    dropout: float = 0.0
    rope_theta: float = 10000.0
    init_depth: int = 20
    adapter_init: Literal["identity_e", "random"] = "identity_e"
    core_norm: Literal["pre", "sandwich"] = "pre"


def _rope_tables(ctx: int, theta: float) -> tuple[Tensor, Tensor]:
    inv = 1.0 / theta ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM)
    ang = torch.outer(torch.arange(ctx, dtype=torch.float64), inv)
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos().float(), ang.sin().float()


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x: (B, H, T, 64); cos/sin: (T, 64)."""
    return x * cos + _rotate_half(x) * sin


class KVCache:
    """Preallocated K/V for one attention layer: (B, H, T_max, head_dim) each; ``length`` positions are filled."""

    def __init__(self, B: int, H: int, T_max: int, head_dim: int, dtype: torch.dtype, device):
        self.k = torch.zeros(B, H, T_max, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.T_max = T_max
        self.length = 0

    def write(self, pos: int, k: Tensor, v: Tensor) -> None:
        """Write (B, H, T, head_dim) at positions [pos, pos + T); overwriting is allowed, gaps are not."""
        T = k.shape[2]
        if pos < 0 or pos > self.length or pos + T > self.T_max:
            raise ValueError(f"write at {pos}..{pos + T} with length {self.length}, T_max {self.T_max}")
        self.k[:, :, pos:pos + T] = k
        self.v[:, :, pos:pos + T] = v
        self.length = max(self.length, pos + T)

    def nbytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d != cfg.n_heads * HEAD_DIM:
            raise ValueError(f"d={cfg.d} must equal n_heads*{HEAD_DIM}")
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d, 3 * cfg.d, bias=False)
        self.out = nn.Linear(cfg.d, cfg.d, bias=False)
        # QK-norm: one RMSNorm over the head dim, shared across heads
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=EPS)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None = None,
                pos: int | None = None) -> Tensor:
        """With ``cache``: x holds positions [pos, pos + T) (``pos`` defaults to ``cache.length``; cos/sin must
        be those positions'); their K/V are written at ``pos`` and the queries attend to cache[:pos + T]."""
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        # QK-norm + RoPE in fp32 (norm weights are fp32), back to the activation dtype for SDPA
        q = apply_rope(self.q_norm(q.float()), cos, sin).to(v.dtype)
        k = apply_rope(self.k_norm(k.float()), cos, sin).to(v.dtype)
        if cache is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            pos = cache.length if pos is None else pos
            cache.write(pos, k, v)
            L = pos + T
            mask = None
            if T > 1:
                mask = (torch.arange(L, device=x.device)[None, :]
                        <= torch.arange(pos, L, device=x.device)[:, None])
            y = F.scaled_dot_product_attention(q, cache.k[:, :, :L].to(q.dtype), cache.v[:, :, :L].to(q.dtype),
                                               attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    """Transformer block, pre-norm (default) or sandwich (plan B, core blocks only)."""

    def __init__(self, cfg: ModelConfig, norm: Literal["pre", "sandwich"] = "pre"):
        super().__init__()
        if norm not in ("pre", "sandwich"):
            raise ValueError(f"unknown norm {norm!r}")
        self.norm = norm
        self.n1 = nn.RMSNorm(cfg.d, eps=EPS)
        self.n2 = nn.RMSNorm(cfg.d, eps=EPS)
        if norm == "sandwich":
            self.n3 = nn.RMSNorm(cfg.d, eps=EPS)
            self.n4 = nn.RMSNorm(cfg.d, eps=EPS)
        self.attn = Attention(cfg)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: KVCache | None = None,
                pos: int | None = None) -> Tensor:
        if self.norm == "pre":
            x = x + self.drop(self.attn(self.n1(x), cos, sin, cache, pos))
            return x + self.drop(self.mlp(self.n2(x)))
        x = self.n2(x + self.drop(self.attn(self.n1(x), cos, sin, cache, pos)))
        return self.n4(x + self.drop(self.mlp(self.n3(x))))


class _LM(nn.Module):
    """Shared parts: tied embedding (x sqrt(d)), RoPE tables, final norm, init."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.n_f = nn.RMSNorm(cfg.d, eps=EPS)
        cos, sin = _rope_tables(cfg.ctx, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self) -> None:
        d = self.cfg.d
        std_in = math.sqrt(2 / (5 * d))
        std_out = math.sqrt(1 / (5 * d * self.cfg.init_depth))
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, std_in)
            elif isinstance(m, nn.RMSNorm):
                nn.init.ones_(m.weight)
        for m in self.modules():
            if isinstance(m, Block):
                nn.init.normal_(m.attn.out.weight, 0.0, std_out)
                nn.init.normal_(m.mlp.down.weight, 0.0, std_out)

    def _embed(self, ids: Tensor, pos: int = 0) -> tuple[Tensor, Tensor, Tensor]:
        T = ids.shape[1]
        if pos + T > self.cfg.ctx:
            raise ValueError(f"sequence length {pos + T} > ctx {self.cfg.ctx}")
        return (self.emb(ids) * math.sqrt(self.cfg.d), self.rope_cos[pos:pos + T], self.rope_sin[pos:pos + T])

    def _head(self, x: Tensor) -> Tensor:
        # fp32 logits even under autocast: the tied head is tiny (676 x d) and the loss wants fp32
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(self.n_f(x.float()), self.emb.weight.float())


class GPT(_LM):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(Block(cfg, "pre") for _ in range(cfg.n_layers))
        self._init_weights()

    def forward(self, ids: Tensor) -> Tensor:
        x, cos, sin = self._embed(ids)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self._head(x)

    @torch.no_grad()
    def prefill(self, ids: Tensor, caches: "Caches") -> Tensor:
        """Run ids (B, T) at positions [caches.pos, caches.pos + T) through the caches; logits (B, T, V)."""
        x, cos, sin = self._embed(ids, caches.pos)
        for b, c in zip(self.blocks, caches.blocks):
            x = b(x, cos, sin, c)
        caches.pos += ids.shape[1]
        return self._head(x)

    def step(self, ids_t: Tensor, caches: "Caches") -> Tensor:
        """One token per sequence (B, 1) -> next-token logits (B, V)."""
        return self.prefill(ids_t, caches)[:, -1]


class LoopedLM(_LM):
    """e = n_e(prelude(x)); h_0 = e; h_i = n_h(core(A([e || h_{i-1}]))); logits = head(n_f(coda(h_r)))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.prelude = nn.ModuleList(Block(cfg, "pre") for _ in range(cfg.prelude))
        self.core = nn.ModuleList(Block(cfg, cfg.core_norm) for _ in range(cfg.core))
        self.coda = nn.ModuleList(Block(cfg, "pre") for _ in range(cfg.coda))
        self.adapter = nn.Linear(2 * cfg.d, cfg.d, bias=False)
        self.n_e = nn.RMSNorm(cfg.d, eps=EPS)
        self.n_h = nn.RMSNorm(cfg.d, eps=EPS)
        self._init_weights()
        self._init_adapter()
        self._mon: dict = {}
        self._pairs: dict = {}

    def _init_adapter(self) -> None:
        d, W = self.cfg.d, self.adapter.weight
        with torch.no_grad():
            if self.cfg.adapter_init == "identity_e":
                W.zero_()
                W[:, :d].copy_(torch.eye(d))
            elif self.cfg.adapter_init == "random":
                nn.init.normal_(W, 0.0, math.sqrt(2 / (5 * 2 * d)))
            else:
                raise ValueError(f"unknown adapter_init {self.cfg.adapter_init!r}")

    def _readout(self, h: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        for b in self.coda:
            h = b(h, cos, sin)
        return self._head(h)

    def forward(self, ids: Tensor, r: int, readout: Literal["last", "all"] = "last") -> Tensor | list[Tensor]:
        if r < 1:
            raise ValueError(f"r must be >= 1, got {r}")
        if readout not in ("last", "all"):
            raise ValueError(f"unknown readout {readout!r}")
        x, cos, sin = self._embed(ids)
        for b in self.prelude:
            x = b(x, cos, sin)
        e = self.n_e(x)
        h = e
        n_nograd = max(0, r - self.cfg.bptt_max)
        outs, norms = [], []
        for i in range(r):
            with torch.no_grad() if i < n_nograd else nullcontext():
                u = self.adapter(torch.cat([e, h], dim=-1)).to(e.dtype)  # residual stream stays fp32
                for b in self.core:
                    u = b(u, cos, sin)
                norms.append(u.detach().float().norm(dim=-1).mean())
                h = self.n_h(u)
                if readout == "all":
                    outs.append(self._readout(h, cos, sin))
        self._mon = {"state_norm": norms, "token_cos": self._token_cos(h.detach())}
        return outs if readout == "all" else self._readout(h, cos, sin)

    def _prelude_cached(self, ids: Tensor, caches: "Caches") -> tuple[Tensor, Tensor, Tensor]:
        x, cos, sin = self._embed(ids, caches.pos)
        for b, c in zip(self.prelude, caches.prelude):
            x = b(x, cos, sin, c, caches.pos)
        return self.n_e(x), cos, sin

    def _iterate_cached(self, e: Tensor, h: Tensor, cos: Tensor, sin: Tensor, layer_caches, pos: int) -> Tensor:
        u = self.adapter(torch.cat([e, h], dim=-1)).to(e.dtype)
        for b, c in zip(self.core, layer_caches):
            u = b(u, cos, sin, c, pos)
        return self.n_h(u)

    def _coda_cached(self, h: Tensor, cos: Tensor, sin: Tensor, caches: "Caches", pos: int) -> Tensor:
        for b, c in zip(self.coda, caches.coda):
            h = b(h, cos, sin, c, pos)
        return self._head(h)

    @torch.no_grad()
    def prefill(self, ids: Tensor, caches: "Caches", r: int) -> Tensor:
        """Fixed depth r: run ids (B, T) at positions [caches.pos, caches.pos + T); logits (B, T, V)."""
        if not 1 <= r <= len(caches.core):
            raise ValueError(f"r={r} needs 1 <= r <= {len(caches.core)} allocated core iterations")
        pos = caches.pos
        e, cos, sin = self._prelude_cached(ids, caches)
        h = e
        for i in range(r):
            h = self._iterate_cached(e, h, cos, sin, caches.core[i], pos)
        out = self._coda_cached(h, cos, sin, caches, pos)
        caches.pos += ids.shape[1]
        return out

    @torch.no_grad()
    def step(self, ids_t: Tensor, caches: "Caches", r: int | None = None, exit_tau: float | None = None,
             r_max: int = 16) -> tuple[Tensor, Tensor]:
        """One token per sequence (B, 1) -> (next-token logits (B, V), exit depth (B,)).

        Without ``exit_tau``: fixed depth ``r``. With ``exit_tau`` (adaptive caches, B = 1): the token exits at the
        first i >= 2 with KL(p_i || p_{i-1}) < exit_tau, or at r_max. Every iteration is read out through the coda,
        whose caches are overwritten at position t (never appended), so they end with the exit iteration's K/V.
        Deepest-available: the exit iteration's core K/V at t are copied to the caches of iterations e+1..r_max.
        """
        if exit_tau is None:
            if r is None:
                raise ValueError("fixed-depth step needs r")
            return self.prefill(ids_t, caches, r)[:, -1], torch.full((ids_t.shape[0],), r, dtype=torch.long,
                                                                     device=ids_t.device)
        if not caches.adaptive or len(caches.core) < r_max or r_max < 2:
            raise ValueError(f"adaptive step needs adaptive caches with >= r_max={r_max} >= 2 iterations")
        if ids_t.shape != (1, 1):
            raise ValueError(f"adaptive step takes ids of shape (1, 1), got {tuple(ids_t.shape)}")
        t = caches.pos
        e, cos, sin = self._prelude_cached(ids_t, caches)
        h, logp_prev, depth = e, None, r_max
        for i in range(1, r_max + 1):
            h = self._iterate_cached(e, h, cos, sin, caches.core[i - 1], t)
            logits = self._coda_cached(h, cos, sin, caches, t)
            logp = F.log_softmax(logits[:, -1].float(), dim=-1)
            if logp_prev is not None:
                kl = (logp.exp() * (logp - logp_prev)).sum(-1).clamp_min(0.0)
                if float(kl) < exit_tau:
                    depth = i
                    break
            logp_prev = logp
        for i in range(depth, r_max):  # deepest available: iterations depth+1..r_max get iteration depth's K/V
            for src, dst in zip(caches.core[depth - 1], caches.core[i]):
                dst.write(t, src.k[:, :, t:t + 1], src.v[:, :, t:t + 1])
        caches.pos += 1
        return logits[:, -1], torch.tensor([depth], dtype=torch.long, device=ids_t.device)

    def _token_cos(self, h: Tensor) -> Tensor:
        flat = h.reshape(-1, h.shape[-1]).float()
        n = flat.shape[0]
        if n < 2:
            return torch.tensor(float("nan"))
        key = (n, flat.device)
        if key not in self._pairs:
            g = torch.Generator().manual_seed(0)
            i = torch.randint(0, n, (N_COS_PAIRS,), generator=g)
            j = (i + torch.randint(1, n, (N_COS_PAIRS,), generator=g)) % n
            self._pairs[key] = (i.to(flat.device), j.to(flat.device))
        i, j = self._pairs[key]
        return F.cosine_similarity(flat[i], flat[j], dim=-1).mean()

    @torch.no_grad()
    def monitors(self) -> dict:
        """Monitors of the last forward call, plus the adapter's state/injection weight ratio."""
        d, W = self.cfg.d, self.adapter.weight.float()
        we = W[:, :d].norm()
        return {
            "state_norm": [float(v) for v in self._mon.get("state_norm", [])],
            "token_cos": float(self._mon["token_cos"]) if "token_cos" in self._mon else float("nan"),
            "wh_we_ratio": float(W[:, d:].norm() / we),
        }


@dataclass
class Caches:
    """KV caches of one model: ``blocks`` (GPT) or ``prelude``/``core[iteration][layer]``/``coda`` (looped).

    ``pos`` is the number of positions already processed (the next token's position).
    """

    blocks: list[KVCache] = field(default_factory=list)
    prelude: list[KVCache] = field(default_factory=list)
    core: list[list[KVCache]] = field(default_factory=list)
    coda: list[KVCache] = field(default_factory=list)
    adaptive: bool = False
    pos: int = 0

    def nbytes(self, part: Literal["blocks", "prelude", "core", "coda"] | None = None) -> int:
        """Reserved bytes (K + V), in total or for one part."""
        parts = ["blocks", "prelude", "core", "coda"] if part is None else [part]
        total = 0
        for p in parts:
            items = getattr(self, p)
            for it in items:
                total += sum(c.nbytes() for c in it) if isinstance(it, list) else it.nbytes()
        return total


def alloc_caches(model: nn.Module, B: int, T_max: int, r: int | None = None, adaptive: bool = False,
                 r_max: int = 16, dtype: torch.dtype | None = None) -> Caches:
    """GPT: one cache per layer. Looped, fixed r: prelude, coda and r x core. Looped adaptive (B = 1 only): r_max x
    core. ``dtype`` defaults to the model's parameter dtype (pass bf16 when generating under bf16 autocast)."""
    p = next(model.parameters())
    dtype = p.dtype if dtype is None else dtype
    cfg = model.cfg
    if T_max > cfg.ctx:
        raise ValueError(f"T_max {T_max} > ctx {cfg.ctx}")

    def mk(n: int) -> list[KVCache]:
        return [KVCache(B, cfg.n_heads, T_max, HEAD_DIM, dtype, p.device) for _ in range(n)]

    if cfg.arch == "gpt":
        return Caches(blocks=mk(cfg.n_layers))
    if adaptive:
        if B != 1:
            raise ValueError(f"adaptive caches need B = 1, got {B}")
        n_iter = r_max
    else:
        if r is None or r < 1:
            raise ValueError(f"fixed-depth looped caches need r >= 1, got {r}")
        n_iter = r
    return Caches(prelude=mk(cfg.prelude), core=[mk(cfg.core) for _ in range(n_iter)], coda=mk(cfg.coda),
                  adaptive=adaptive)


def load_checkpoint(path: str | Path, device="cpu") -> nn.Module:
    """{best,final}.pt = {"model": state_dict, "model_cfg": asdict(ModelConfig)} -> model on ``device``, eval mode."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ModelConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.arch == "gpt":
        return GPT(cfg)
    if cfg.arch == "looped":
        return LoopedLM(cfg)
    raise ValueError(f"unknown arch {cfg.arch!r}")


def compile_regional(model: nn.Module) -> None:
    """Compile each Block in place; the loop over r stays in Python."""
    for m in model.modules():
        if isinstance(m, Block):
            m.compile()
