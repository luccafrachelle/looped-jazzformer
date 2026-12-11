import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from jazzloop import guard
from jazzloop.corpus import TokenStore
from jazzloop.generate import generate, sample_top_p, truncate_eos
from jazzloop.model import KVCache, ModelConfig, alloc_caches, build_model
from jazzloop.tokenizer import DUR, PITCH, TIME, VEL

ROOT = Path(__file__).resolve().parents[1]


def small(arch, **kw):
    base = dict(arch=arch, d=128, n_heads=2, d_ff=256, vocab=50, ctx=64, n_layers=3,
                prelude=1, core=2, coda=1, adapter_init="random")
    base.update(kw)
    return ModelConfig(**base)


def _model(arch, seed=0, **kw):
    torch.manual_seed(seed)
    m = build_model(small(arch, **kw)).eval()
    if arch == "looped":
        # a stronger state path so that iterations differ visibly (the init adapter is close to [I || 0])
        with torch.no_grad():
            m.adapter.weight.mul_(4.0)
    return m


def _ids(B, T, V=50, seed=1):
    return torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def test_cache_equals_full_gpt():
    m = _model("gpt")
    ids = _ids(2, 20)
    full = m(ids)
    caches = alloc_caches(m, 2, 20)
    for t in range(20):
        lg = m.step(ids[:, t:t + 1], caches)
        torch.testing.assert_close(lg, full[:, t], atol=1e-4, rtol=0)
    assert caches.pos == 20


@pytest.mark.parametrize("core_norm", ["pre", "sandwich"])
@torch.no_grad()
def test_cache_equals_full_looped_fixed_r(core_norm):
    m = _model("looped", core_norm=core_norm)
    ids = _ids(2, 20)
    full = m(ids, r=3)
    caches = alloc_caches(m, 2, 20, r=3)
    for t in range(20):
        lg, depth = m.step(ids[:, t:t + 1], caches, r=3, exit_tau=None)
        torch.testing.assert_close(lg, full[:, t], atol=1e-4, rtol=0)
        assert depth.tolist() == [3, 3]
    # multi-token prefill then steps gives the same as well
    caches = alloc_caches(m, 2, 20, r=3)
    pre = m.prefill(ids[:, :12], caches, r=3)
    torch.testing.assert_close(pre, full[:, :12], atol=1e-4, rtol=0)
    for t in range(12, 20):
        lg, _ = m.step(ids[:, t:t + 1], caches, r=3, exit_tau=None)
        torch.testing.assert_close(lg, full[:, t], atol=1e-4, rtol=0)


@pytest.mark.parametrize("core_norm", ["pre", "sandwich"])
@torch.no_grad()
def test_adaptive_tau_zero_equals_rmax_multistep(core_norm):
    m = _model("looped", core_norm=core_norm)
    r_max = 5
    ids = _ids(1, 8)
    full = m(ids, r=r_max)
    caches = alloc_caches(m, 1, 8, adaptive=True, r_max=r_max)
    for t in range(8):
        lg, depth = m.step(ids[:, t:t + 1], caches, r=None, exit_tau=0.0, r_max=r_max)
        assert depth.tolist() == [r_max]
        torch.testing.assert_close(lg, full[:, t], atol=1e-4, rtol=0)


@torch.no_grad()
def test_coda_probe_overwrites():
    m = _model("looped")
    r_max = 6
    ids = _ids(1, 12)
    caches = alloc_caches(m, 1, 12, adaptive=True, r_max=r_max)
    depths = []
    for t in range(12):
        tau = [0.0, 1e-3, float("inf")][t % 3]
        _, depth = m.step(ids[:, t:t + 1], caches, r=None, exit_tau=tau, r_max=r_max)
        depths.append(int(depth))
        assert all(c.length == t + 1 for c in caches.coda)
        assert all(c.length == t + 1 for it in caches.core for c in it)
        assert all(c.length == t + 1 for c in caches.prelude)
    assert depths[0::3] == [r_max] * 4 and depths[2::3] == [2] * 4


@torch.no_grad()
def test_deepest_available_copy():
    m = _model("looped")
    r_max = 5
    ids = _ids(1, 6)
    caches = alloc_caches(m, 1, 6, adaptive=True, r_max=r_max)
    m.step(ids[:, :1], caches, r=None, exit_tau=0.0, r_max=r_max)  # t=0 runs all r_max iterations
    _, depth = m.step(ids[:, 1:2], caches, r=None, exit_tau=float("inf"), r_max=r_max)  # t=1 exits at 2
    assert depth.tolist() == [2]
    for layer in range(len(m.core)):
        it2 = caches.core[1][layer]
        assert not torch.equal(it2.k[:, :, 1], caches.core[0][layer].k[:, :, 1])
        assert it2.k[:, :, 1].abs().sum() > 0
        for i in range(2, r_max):
            c = caches.core[i][layer]
            assert torch.equal(c.k[:, :, 1], it2.k[:, :, 1]) and torch.equal(c.v[:, :, 1], it2.v[:, :, 1])
            # position 0 still holds its own (deeper) iteration
            assert not torch.equal(c.k[:, :, 0], it2.k[:, :, 0])


def test_cache_alloc_scales_with_r():
    m = _model("looped")
    c2 = alloc_caches(m, 3, 40, r=2)
    c4 = alloc_caches(m, 3, 40, r=4)
    assert c2.nbytes("core") * 2 == c4.nbytes("core")
    assert alloc_caches(m, 3, 40, r=2, r_max=8).nbytes("core") == alloc_caches(m, 3, 40, r=2, r_max=16).nbytes("core")
    assert c2.nbytes("prelude") == c4.nbytes("prelude") and c2.nbytes() > c2.nbytes("core")
    # one KVCache: B * H * T * 64 * 2 (K and V) * 4 bytes (fp32)
    per = 3 * 2 * 40 * 64 * 2 * 4
    assert c4.nbytes("core") == 4 * len(m.core) * per
    assert len(alloc_caches(m, 1, 40, adaptive=True, r_max=7).core) == 7
    with pytest.raises(ValueError):
        alloc_caches(m, 2, 40, adaptive=True, r_max=7)
    with pytest.raises(ValueError):
        alloc_caches(m, 2, 40)  # looped fixed needs r
    g = _model("gpt")
    assert len(alloc_caches(g, 2, 40).blocks) == 3


def test_kvcache_write():
    c = KVCache(1, 2, 5, 64, torch.float32, "cpu")
    k = torch.randn(1, 2, 2, 64)
    c.write(0, k, k)
    assert c.length == 2
    c.write(1, k[:, :, :1], k[:, :, :1])  # overwrite, no append
    assert c.length == 2
    with pytest.raises(ValueError):
        c.write(3, k, k)  # would leave a gap
    with pytest.raises(ValueError):
        c.write(4, k, k)  # past T_max


def test_max_batch_chunks():
    m = _model("looped", ctx=32)
    prompts = _ids(70, 6)
    out, st = generate(m, prompts, 5, r=2, seed=7, max_batch=32)
    assert out.shape == (70, 5) and st["n_chunks"] == 3
    parts = [generate(m, prompts[a:b], 5, r=2, seed=7 + k, max_batch=32)[0]
             for k, (a, b) in enumerate([(0, 32), (32, 64), (64, 70)])]
    assert torch.equal(out, torch.cat(parts))
    out2, _ = generate(m, prompts, 5, r=2, seed=7, max_batch=32)
    assert torch.equal(out, out2)
    assert st["mean_exit_depth"] == 2.0 and st["tokens_per_s"] > 0 and st["cache_bytes"] > 0


def test_generate_adaptive_chunks_of_one():
    m = _model("looped", ctx=32)
    prompts = _ids(3, 4)
    out, st = generate(m, prompts, 4, exit_tau=1e-3, r_max=5, max_batch=32)
    assert out.shape == (3, 4) and st["n_chunks"] == 3
    assert 2.0 <= st["mean_exit_depth"] <= 5.0
    assert st["cache_bytes"] == alloc_caches(m, 1, 8, adaptive=True, r_max=5).nbytes()
    g = _model("gpt", ctx=32)
    out, st = generate(g, prompts, 4)
    assert out.shape == (3, 4) and st["mean_exit_depth"] is None


def test_top_p():
    logits = torch.tensor([0.4, 0.3, 0.2, 0.1]).log().expand(4000, 4)
    g = torch.Generator().manual_seed(0)
    s = sample_top_p(logits, 0.5, 1.0, g)
    assert set(s.tolist()) == {0, 1}
    frac0 = (s == 0).float().mean().item()
    assert abs(frac0 - 4 / 7) < 0.03
    s = sample_top_p(logits, 1.0, 1.0, g)
    assert set(s.tolist()) == {0, 1, 2, 3}


def test_generated_decodes(tok):
    torch.manual_seed(0)
    m = build_model(small("looped", vocab=tok.vocab_size)).eval()
    out, _ = generate(m, _ids(2, 4, V=tok.vocab_size), 40, r=2)
    for row in out:
        notes, viol = tok.decode(row.numpy())
        assert isinstance(viol, int) and viol >= 0 and len(notes) >= 0


def _toks(tok):
    first = lambda k: int(np.flatnonzero(tok.type_of == k)[0])  # noqa: E731
    return first(TIME), first(PITCH), first(VEL), first(DUR)


def test_decode_split_seam(tok):
    T, P, V, D = _toks(tok)
    # the prompt ends mid-note (Pitch Velocity | Duration): decoding the continuation alone loses that note
    prompt, cont = [T, P, V, D, T, P, V], [D, T, P, V, D]
    assert tok.decode(cont)[1] == 1 and len(tok.decode(cont)[0]) == 1
    before, after, vb, va = tok.decode_split(prompt + cont, len(prompt))
    full, vf = tok.decode(prompt + cont)
    assert (len(before), len(after), vb, va, vf) == (1, 2, 0, 0, 0)
    dt = int(tok.ticks_of[T])
    assert after["onset"].tolist() == [0, dt]  # relative to the time cursor at the seam (2 * dt)
    assert full["onset"].tolist() == [dt, 2 * dt, 3 * dt]
    # a chord completed inside the prompt at the seam's time stays in the prompt
    prompt, cont = [T, P, V, D, P, V, D], [P, V, D]
    before, after, vb, va = tok.decode_split(prompt + cont, len(prompt))
    assert (len(before), len(after), vb, va) == (2, 1, 0, 0)
    # violations: before the seam vs from the seam onward
    before, after, vb, va = tok.decode_split([V, P, V, D] + [D, P, V], 4)
    assert (vb, va, len(after)) == (1, 2, 0)


def test_truncate_eos(tok):
    x = np.array([5, 6, tok.eos, 7, tok.eos, 8])
    kept, pos, n = truncate_eos(x, tok.eos)
    assert kept.tolist() == [5, 6] and pos == 2 and n == 2
    kept, pos, n = truncate_eos(np.array([5, 6]), tok.eos)
    assert kept.tolist() == [5, 6] and pos is None and n == 0


# ---------------------------------------------------------------- scripts


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _piece(tok, rng, n_notes):
    ids = [tok.bos]
    pitch = np.flatnonzero(tok.type_of == PITCH)
    vel = np.flatnonzero(tok.type_of == VEL)
    dur = np.flatnonzero(tok.type_of == DUR)
    time = np.flatnonzero(tok.type_of == TIME)
    for _ in range(n_notes):
        if rng.random() < 0.5:
            ids.append(int(rng.choice(time)))
        ids += [int(rng.choice(pitch)), int(rng.choice(vel)), int(rng.choice(dur))]
    return np.array(ids + [tok.eos], dtype=np.uint16)


def _corpus(tok, data, splits):
    rng = np.random.default_rng(0)
    ids = [_piece(tok, rng, 40) for _ in splits]
    pieces = pd.DataFrame({"split": splits, "group": [f"g{i}" for i in range(len(splits))],
                           "has_title_in_train": False})
    TokenStore.write(data / "pijama" / "tokens", ids, pieces)
    return TokenStore(data / "pijama" / "tokens")


def _prereg(results):
    results.mkdir(parents=True, exist_ok=True)
    (results / "prereg.md").write_text("prereg\n")
    (results / "prereg.sha256").write_text(hashlib.sha256(b"prereg\n").hexdigest() + "  prereg.md\n")


def test_make_prompts_guard_and_boundaries(tok, tok_path, tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    data = tmp_path / "corpus"
    store = _corpus(tok, data, ["train", "val", "val", "test", "test", "val"])
    mp = _load_script("make_prompts")
    out = tmp_path / "prompts"
    common = ["--data", str(data), "--out", str(out), "--n", "2", "--len", "20", "--cont", "30",
              "--tokenizer", str(tok_path)]
    assert mp.main([*common, "--split", "test"]) == 1
    assert "bloqueado" in capsys.readouterr().err
    assert not out.exists()

    assert mp.main([*common, "--split", "val", "--n", "3"]) == 0
    z = np.load(out / "val_prompts.npz")
    assert z["prompts"].shape == (3, 20) and z["cont"].shape == (3, 30)
    assert str(z["split"]) == "val"
    assert set(z["piece_id"].tolist()) == {1, 2, 5}
    for p, c, pid, off in zip(z["prompts"], z["cont"], z["piece_id"], z["offset"]):
        x = np.asarray(store.get(int(pid))).astype(np.int64)
        assert off >= 1 and off + 50 <= len(x)
        assert tok.type_of[x[off]] in (PITCH, TIME) and tok.type_of[x[off - 1]] == DUR
        assert np.array_equal(p, x[off:off + 20]) and np.array_equal(c, x[off + 20:off + 50])
    csv = pd.read_csv(out / "val_prompts.csv")
    assert csv["piece_id"].tolist() == z["piece_id"].tolist() and csv["offset"].tolist() == z["offset"].tolist()
    # same seed -> same prompts
    assert mp.main([*common, "--split", "val", "--n", "3", "--out", str(tmp_path / "p2")]) == 0
    assert np.array_equal(np.load(tmp_path / "p2" / "val_prompts.npz")["offset"], z["offset"])

    _prereg(results)
    assert mp.main([*common, "--split", "test"]) == 0
    assert set(np.load(out / "test_prompts.npz")["piece_id"].tolist()) == {3, 4}


def _save_ckpt(path, model):
    torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(model.cfg)}, path)


def test_generate_script(tok, tok_path, tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    run = tmp_path / "runs" / "L"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    _save_ckpt(run / "final.pt", build_model(small("looped", vocab=tok.vocab_size)))
    rng = np.random.default_rng(0)
    prompts = np.stack([_piece(tok, rng, 6)[1:17] for _ in range(3)]).astype(np.int64)
    for split in ("val", "test"):
        np.savez(tmp_path / f"{split}_prompts.npz", prompts=prompts, cont=np.zeros((3, 10), np.int64),
                 piece_id=np.arange(3), offset=np.ones(3, np.int64), split=np.array(split))
    gen = _load_script("generate")
    out = tmp_path / "gen" / "L4"
    common = ["--run", str(run), "--r", "2", "--samples", "2", "--out", str(out), "--max-batch", "2",
              "--tokenizer", str(tok_path)]
    assert gen.main([*common, "--prompts", str(tmp_path / "test_prompts.npz")]) == 1
    assert "bloqueado" in capsys.readouterr().err
    assert not out.exists()

    assert gen.main([*common, "--prompts", str(tmp_path / "val_prompts.npz")]) == 0
    assert len(list(out.glob("p*_s?.mid"))) == 6 and len(list(out.glob("p*_s?_full.mid"))) == 6
    z = np.load(out / "ids.npz")
    assert z["ids"].shape == (3, 2, 10)
    st = json.loads((out / "stats.json").read_text())
    assert st["r"] == 2 and st["mean_exit_depth"] == 2.0 and len(st["violations"]) == 3
    assert st["n_new"] == 10

    out2 = tmp_path / "gen" / "Lad"
    assert gen.main(["--run", str(run), "--exit-tau", "1e-3", "--r-max", "4", "--samples", "1", "--out", str(out2),
                     "--prompts", str(tmp_path / "val_prompts.npz"), "--n-new", "5", "--tokenizer", str(tok_path)]) == 0
    assert np.load(out2 / "ids.npz")["ids"].shape == (3, 1, 5)
    assert json.loads((out2 / "stats.json").read_text())["exit_tau"] == 1e-3


def test_generate_script_seam_and_eos(tok, tok_path, tmp_path, monkeypatch):
    import symusic

    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    run = tmp_path / "runs" / "G"
    run.mkdir(parents=True)
    _save_ckpt(run / "final.pt", build_model(small("gpt", vocab=tok.vocab_size)))
    T, P, V, D = _toks(tok)
    prompts = np.array([[T, P, V, D, T, P, V], [T, P, V, D, T, P, V]], dtype=np.int64)  # both end mid-note
    np.savez(tmp_path / "val_prompts.npz", prompts=prompts, cont=np.zeros((2, 6), np.int64),
             piece_id=np.arange(2), offset=np.ones(2, np.int64), split=np.array("val"))
    conts = torch.tensor([[D, T, P, V, D, T], [D, tok.eos, P, V, D, tok.eos]])
    gen = _load_script("generate")
    monkeypatch.setattr(gen, "generate", lambda model, prompts, n_new, **kw: (
        conts, {"mean_exit_depth": None, "tokens_per_s": 1.0, "cache_bytes": 0, "n_chunks": 1, "seconds": 1.0}))
    out = tmp_path / "gen" / "G"
    assert gen.main(["--run", str(run), "--samples", "1", "--out", str(out),
                     "--prompts", str(tmp_path / "val_prompts.npz"), "--tokenizer", str(tok_path)]) == 0
    st = json.loads((out / "stats.json").read_text())
    # the straddling note completes without a violation; prompt 0 ends with a lone TimeShift (no violation)
    assert st["violations"] == [[0], [0]]
    assert st["eos_pos"] == [[None], [1]] and st["eos_count"] == [[0], [2]]
    assert st["n_tokens_decoded"] == 6 + 1
    assert np.array_equal(np.load(out / "ids.npz")["ids"][:, 0], conts.numpy())  # raw ids kept

    def n_notes(path):
        return sum(len(tr.notes) for tr in symusic.Score(str(path)).tracks)

    assert n_notes(out / "p000_s0.mid") == 2 and n_notes(out / "p000_s0_full.mid") == 3
    assert n_notes(out / "p001_s0.mid") == 1 and n_notes(out / "p001_s0_full.mid") == 2  # cut at the first EOS
