import math

import pytest
import torch

from jazzloop.depth import DepthSampler
from jazzloop.model import GPT, Block, LoopedLM, ModelConfig, build_model, compile_regional

D = 768


def small(arch, **kw):
    """Small config for behavioral tests (head_dim stays 64)."""
    base = dict(arch=arch, d=128, n_heads=2, d_ff=256, vocab=50, ctx=64, n_layers=3,
                prelude=1, core=2, coda=1)
    base.update(kw)
    return ModelConfig(**base)


def non_embedding(model):
    return sum(p.numel() for p in model.parameters()) - model.emb.weight.numel()


def test_param_counts():
    torch.manual_seed(0)
    g8 = build_model(ModelConfig(arch="gpt", n_layers=8))
    g20 = build_model(ModelConfig(arch="gpt", n_layers=20))
    l4 = build_model(ModelConfig(arch="looped"))
    assert isinstance(g8, GPT) and isinstance(l4, LoopedLM)
    assert abs(non_embedding(g8) / 1e6 - 56.6) <= 0.1
    assert abs(non_embedding(g20) / 1e6 - 141.6) <= 0.1
    assert abs(non_embedding(l4) / 1e6 - 57.8) <= 0.1
    assert l4.adapter.weight.numel() == 2 * D * D  # 1.18M
    assert abs(l4.adapter.weight.numel() / 1e6 - 1.18) <= 0.005
    for m in (g8, g20, l4):
        assert m.emb.weight.numel() == 676 * 768


@pytest.mark.parametrize("arch", ["gpt", "looped"])
def test_causal_gpt_and_looped(arch):
    torch.manual_seed(0)
    cfg = small(arch, adapter_init="random")
    model = build_model(cfg).eval()
    ids = torch.randint(0, cfg.vocab, (2, 20))
    t = 11
    ids2 = ids.clone()
    ids2[:, t] = (ids2[:, t] + 7) % cfg.vocab
    kw = {} if arch == "gpt" else {"r": 3}
    with torch.no_grad():
        a, b = model(ids, **kw), model(ids2, **kw)
    assert torch.allclose(a[:, :t], b[:, :t], atol=1e-6)
    assert not torch.allclose(a[:, t:], b[:, t:], atol=1e-3)


def test_identity_init_ignores_state():
    torch.manual_seed(0)
    model = build_model(small("looped")).eval()
    ids = torch.randint(0, 50, (2, 16))
    with torch.no_grad():
        l1, l5 = model(ids, r=1), model(ids, r=5)
    assert torch.allclose(l1, l5, atol=1e-5)


def test_random_adapter_uses_state():
    torch.manual_seed(0)
    model = build_model(small("looped", adapter_init="random")).eval()
    ids = torch.randint(0, 50, (2, 16))
    with torch.no_grad():
        l1, l5 = model(ids, r=1), model(ids, r=5)
    assert (l1 - l5).abs().max() > 1e-2


@pytest.mark.parametrize("r,bptt_max", [(5, 8), (10, 8)])
def test_readout_all_matches_forward_each_r(r, bptt_max):
    torch.manual_seed(0)
    model = build_model(small("looped", adapter_init="random", bptt_max=bptt_max)).eval()
    ids = torch.randint(0, 50, (2, 16))
    outs = model(ids, r=r, readout="all")
    assert isinstance(outs, list) and len(outs) == r
    for i in range(1, r + 1):
        with torch.no_grad():
            ref = model(ids, r=i)
        assert torch.allclose(outs[i - 1].detach(), ref, atol=1e-5), i
    # last readout equals the default ("last") forward
    assert torch.allclose(outs[-1].detach(), model(ids, r=r).detach(), atol=1e-6)
    # iterations past the no-grad prefix carry a graph; the prefix does not
    n_nograd = max(0, r - bptt_max)
    assert [o.requires_grad for o in outs] == [False] * n_nograd + [True] * (r - n_nograd)


def test_bptt_truncation():
    torch.manual_seed(0)
    model = build_model(small("looped", adapter_init="random", bptt_max=8)).train()
    calls = []
    model.core[0].register_forward_hook(lambda m, i, o: calls.append(torch.is_grad_enabled()))
    ids = torch.randint(0, 50, (2, 16))
    logits = model(ids, r=10)
    assert len(calls) == 10
    assert calls == [False] * 2 + [True] * 8
    logits.float().pow(2).mean().backward()
    assert model.prelude[0].attn.qkv.weight.grad is not None
    assert model.adapter.weight.grad is not None
    # r <= bptt_max: full BPTT
    calls.clear()
    model(ids, r=4)
    assert calls == [True] * 4


def test_init_stds():
    torch.manual_seed(0)
    model = build_model(ModelConfig(arch="gpt", n_layers=8))
    blk = model.blocks[0]
    q = blk.attn.qkv.weight[:D]
    s_in = math.sqrt(2 / (5 * D))
    s_out = math.sqrt(1 / (5 * D * 20))
    assert abs(q.std().item() / s_in - 1) < 0.05
    assert abs(blk.attn.out.weight.std().item() / s_out - 1) < 0.05
    assert abs(blk.mlp.down.weight.std().item() / s_out - 1) < 0.05
    assert abs(blk.mlp.gate_up.weight.std().item() / s_in - 1) < 0.05
    assert abs(model.emb.weight.std().item() / s_in - 1) < 0.05
    assert torch.all(blk.n1.weight == 1) and torch.all(blk.attn.q_norm.weight == 1)
    # output-projection init follows init_depth
    m8 = build_model(ModelConfig(arch="gpt", n_layers=2, init_depth=8))
    s8 = math.sqrt(1 / (5 * D * 8))
    assert abs(m8.blocks[0].attn.out.weight.std().item() / s8 - 1) < 0.05
    # adapter init
    l4 = build_model(ModelConfig(arch="looped", prelude=1, core=1, coda=1))
    W = l4.adapter.weight
    assert torch.equal(W[:, :D], torch.eye(D)) and torch.all(W[:, D:] == 0)
    lr = build_model(ModelConfig(arch="looped", prelude=1, core=1, coda=1, adapter_init="random"))
    s_ad = math.sqrt(2 / (5 * 2 * D))
    assert abs(lr.adapter.weight.std().item() / s_ad - 1) < 0.05


def _n_norms(block):
    return sum(isinstance(m, torch.nn.RMSNorm) for m in block.children())


def test_core_sandwich_variant():
    torch.manual_seed(0)
    model = build_model(small("looped", core_norm="sandwich"))
    assert all(_n_norms(b) == 4 and b.norm == "sandwich" for b in model.core)
    assert all(_n_norms(b) == 2 and b.norm == "pre" for b in [*model.prelude, *model.coda])
    ids = torch.randint(0, 50, (2, 16))
    out = model(ids, r=3)
    assert out.shape == (2, 16, 50) and torch.isfinite(out).all()
    gpt = build_model(small("gpt", core_norm="sandwich"))
    assert all(_n_norms(b) == 2 and b.norm == "pre" for b in gpt.blocks)


def test_block_cache_not_implemented():
    blk = Block(ModelConfig(arch="gpt", d=128, n_heads=2, d_ff=256))
    x = torch.randn(1, 4, 128)
    cos, sin = torch.ones(4, 64), torch.zeros(4, 64)
    with pytest.raises(NotImplementedError):
        blk(x, cos, sin, cache=object())


def test_monitors():
    torch.manual_seed(0)
    model = build_model(small("looped"))
    ids = torch.randint(0, 50, (2, 16))
    model(ids, r=3)
    mon = model.monitors()
    assert len(mon["state_norm"]) == 3 and all(v > 0 for v in mon["state_norm"])
    assert -1 <= mon["token_cos"] <= 1
    assert mon["wh_we_ratio"] == 0.0  # identity_e init: state block is zero
    model.adapter.weight.data.normal_()
    model(ids, r=2)
    assert len(model.monitors()["state_norm"]) == 2
    assert model.monitors()["wh_we_ratio"] > 0


def test_depth_sampler():
    a = DepthSampler(mean=4.0, sigma=0.5, cap=12, seed=0)
    xs = torch.tensor([a.sample() for _ in range(200_000)], dtype=torch.float64)
    assert abs(xs.mean().item() - 3.98) <= 0.02
    assert abs((xs == 1).double().mean().item() - 0.103) <= 0.005
    assert xs.max().item() == 12 and xs.min().item() >= 1
    b = DepthSampler(seed=0)
    assert [b.sample() for _ in range(50)] == [int(v) for v in xs[:50]]
    # state round-trip
    c = DepthSampler(seed=3)
    [c.sample() for _ in range(17)]
    st = c.state_dict()
    nxt = [c.sample() for _ in range(20)]
    d = DepthSampler(seed=99)
    d.load_state_dict(st)
    assert [d.sample() for _ in range(20)] == nxt


@pytest.mark.gpu
@pytest.mark.parametrize("cfg", [ModelConfig(arch="gpt", n_layers=20), ModelConfig(arch="looped")],
                         ids=["G20", "L4"])
def test_compile_matches_eager(cfg):
    torch.manual_seed(0)
    model = build_model(cfg).cuda().eval()
    ids = torch.randint(0, cfg.vocab, (1, 128), device="cuda")
    kw = {} if cfg.arch == "gpt" else {"r": 4}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager = model(ids, **kw).float()
        compile_regional(model)
        comp = model(ids, **kw).float()
    assert torch.allclose(comp, eager, atol=2e-2)
