"""GPT baselines and the looped LM (prelude -> shared core x r -> coda), PLAN §6."""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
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

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        # QK-norm + RoPE in fp32 (norm weights are fp32), back to the activation dtype for SDPA
        q = apply_rope(self.q_norm(q.float()), cos, sin).to(v.dtype)
        k = apply_rope(self.k_norm(k.float()), cos, sin).to(v.dtype)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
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

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, cache: "KVCache | None" = None) -> Tensor:
        if cache is not None:
            raise NotImplementedError("KV cache path is not implemented yet")
        if self.norm == "pre":
            x = x + self.drop(self.attn(self.n1(x), cos, sin))
            return x + self.drop(self.mlp(self.n2(x)))
        x = self.n2(x + self.drop(self.attn(self.n1(x), cos, sin)))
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

    def _embed(self, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        T = ids.shape[1]
        if T > self.cfg.ctx:
            raise ValueError(f"sequence length {T} > ctx {self.cfg.ctx}")
        return self.emb(ids) * math.sqrt(self.cfg.d), self.rope_cos[:T], self.rope_sin[:T]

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
