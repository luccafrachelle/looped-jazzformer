import pytest

from jazzloop.flops import infer_flops_per_token, param_counts, pln_distribution, train_flops_per_token
from jazzloop.model import ModelConfig, build_model

G8 = ModelConfig(arch="gpt", n_layers=8)
G20 = ModelConfig(arch="gpt", n_layers=20)
L4 = ModelConfig(arch="looped", r_mode="fixed", r_fixed=4)
LR = ModelConfig(arch="looped", r_mode="pln", r_mean=4.0, r_sigma=0.5, r_cap=12)


def test_pln_distribution():
    p = pln_distribution(4.0, 0.5, 12, n=400_000)
    assert sum(p.values()) == pytest.approx(1.0)
    assert set(p) == set(range(1, 13)) or set(p) <= set(range(1, 13))
    assert sum(r * q for r, q in p.items()) == pytest.approx(3.98, abs=0.05)
    assert p[1] == pytest.approx(0.10, abs=0.01)


def test_train_flops_table():
    g = 1e9
    assert train_flops_per_token(G8) / g == pytest.approx(0.42, abs=0.01)
    assert train_flops_per_token(G20) / g == pytest.approx(1.04, abs=0.01)
    assert train_flops_per_token(L4) / g == pytest.approx(1.07, abs=0.01)
    assert train_flops_per_token(LR, pln_distribution(4.0, 0.5, 12)) / g == pytest.approx(1.05, abs=0.01)
    assert train_flops_per_token(LR) / g == pytest.approx(1.05, abs=0.01)  # default r_dist from cfg


def test_train_flops_no_grad_loops_cost_forward_only():
    cfg = ModelConfig(arch="looped", bptt_max=8)
    a, b = train_flops_per_token(cfg, {9: 1.0}), train_flops_per_token(cfg, {8: 1.0})
    # the 9th iteration runs without grad: forward only (1/3 of a full iteration)
    it = infer_flops_per_token(cfg, r=9) - infer_flops_per_token(cfg, r=8)
    assert b - a == pytest.approx(-it, rel=1e-9)


def test_infer_flops_table():
    g = 1e9
    assert infer_flops_per_token(G8) / g == pytest.approx(0.14, abs=0.005)
    assert infer_flops_per_token(G20) / g == pytest.approx(0.35, abs=0.005)
    assert infer_flops_per_token(L4) / g == pytest.approx(0.36, abs=0.005)
    # the spec coefficients are rounded to 3 digits: the linear fit drifts ~0.0004 GFLOP per extra r,
    # so +-0.005 holds up to r=14 (cap is 12); beyond that use 1 % relative.
    for r in range(1, 25):
        got, want = infer_flops_per_token(LR, r=r) / g, 0.069 + 0.072 * r
        assert got == pytest.approx(want, abs=0.005) if r <= 12 else got == pytest.approx(want, rel=0.01)


def _analytic_non_embedding(cfg):
    d, f = cfg.d, cfg.d_ff
    block = 4 * d * d + 3 * d * f + 2 * d + 2 * 64  # attn + swiglu + 2 RMSNorm + q/k norm
    if cfg.arch == "gpt":
        return cfg.n_layers * block + d
    n = cfg.prelude + cfg.core + cfg.coda
    return n * block + 2 * d * d + 3 * d  # adapter + n_e, n_h, n_f


@pytest.mark.parametrize("cfg", [G8, L4])
def test_param_counts_match_model(cfg):
    small = ModelConfig(**{**cfg.__dict__, "d": 128, "n_heads": 2, "d_ff": 256, "ctx": 64, "vocab": 50})
    for c in (small,):
        pc = param_counts(build_model(c))
        assert pc["non_embedding"] == _analytic_non_embedding(c)
        assert pc["total"] == pc["non_embedding"] + c.vocab * c.d
    pc = param_counts(build_model(cfg))
    assert pc["non_embedding"] == _analytic_non_embedding(cfg)
    assert pc["non_embedding"] / 1e6 == pytest.approx(56.6 if cfg.arch == "gpt" else 57.8, abs=0.05)
    assert pc["adapter"] == (0 if cfg.arch == "gpt" else 2 * cfg.d * cfg.d)
    assert pc["unique_layers"] == 8
