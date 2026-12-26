import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from jazzloop import guard
from jazzloop.corpus import TokenStore
from jazzloop.evaluate import evaluate_pieces, summarize
from jazzloop.model import ModelConfig, build_model
from jazzloop.ngram import KneserNey4, UnigramByType
from jazzloop.tokenizer import PITCH

ROOT = Path(__file__).resolve().parents[1]
V = 676


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _store(d, lengths, seed=0, splits=None):
    rng = np.random.default_rng(seed)
    ids = [rng.integers(0, V, n).astype(np.uint16) for n in lengths]
    pieces = pd.DataFrame({"split": splits or ["val"] * len(lengths),
                           "group": [f"g{i % 2}" for i in range(len(lengths))],
                           "seconds": [10.0 + i for i in range(len(lengths))]})
    TokenStore.write(d, ids, pieces)
    return TokenStore(d)


class ConstModel(nn.Module):
    """Constant (zero) logits: every target costs log2(V) bits."""

    def forward(self, ids):
        return torch.zeros(*ids.shape, V)


class BigramModel(nn.Module):
    """Logits depend only on the current input token, so windowing cannot change any target's bits."""

    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(V, V)
        nn.init.normal_(self.table.weight, 0.0, 2.0)

    def forward(self, ids):
        return self.table(ids)


def _bigram_bits(model, seq):
    seq = torch.as_tensor(np.asarray(seq, dtype=np.int64))
    lp = torch.log_softmax(model.table.weight[seq[:-1]].double(), dim=-1)
    return (-lp.gather(1, seq[1:, None])[:, 0] / np.log(2)).detach().numpy()


LENGTHS = [1, 2, 17, 40, 16, 33]


def test_uniform_model_bpn(tok, tmp_path):
    st = _store(tmp_path / "s", LENGTHS)
    df = evaluate_pieces(ConstModel(), st, st.ids("val"), tok, seq_len=16, stride=8, micro_bs=3)
    n_tokens = sum(n - 1 for n in LENGTHS if n >= 2)
    assert int(df["n_tokens"].sum()) == n_tokens
    n_notes = sum(int((tok.type_of[st.get(i)[1:]] == PITCH).sum()) for i in range(len(LENGTHS)))
    assert int(df["n_notes"].sum()) == n_notes > 0
    s = summarize(df)
    assert s["bpn"] == pytest.approx(np.log2(V) * n_tokens / n_notes, rel=1e-6)  # fp32 logits
    assert s["nats_per_token"] == pytest.approx(np.log(V), rel=1e-6)  # fp32 logits
    assert s["bits_per_second"] == pytest.approx(np.log2(V) * n_tokens / df["seconds"].sum(), rel=1e-6)  # fp32 logits
    assert list(df["piece_id"]) == list(range(len(LENGTHS)))
    assert list(df["group"]) == [f"g{i % 2}" for i in range(len(LENGTHS))]


def test_type_decomposition_sums(tok, tmp_path):
    st = _store(tmp_path / "s", LENGTHS, seed=1)
    torch.manual_seed(0)
    df = evaluate_pieces(BigramModel(), st, st.ids("val"), tok, seq_len=16, stride=8, micro_bs=3)
    parts = df[["bits_time", "bits_pitch", "bits_vel", "bits_dur", "bits_special"]].sum(axis=1)
    np.testing.assert_allclose(parts, df["bits_total"], rtol=1e-12)
    assert (df.loc[df["n_tokens"] > 0, "bits_total"] > 0).all()
    s = summarize(df)
    assert s["bpn"] > s["bpn_time"] + s["bpn_pitch"] + s["bpn_vel"] + s["bpn_dur"] - 1e-9
    m = BigramModel()
    df = evaluate_pieces(m, st, st.ids("val"), tok, seq_len=16, stride=8, micro_bs=3)
    for p in range(len(LENGTHS)):
        seq = st.get(p).astype(np.int64)
        if len(seq) < 2:
            continue
        b, ty = _bigram_bits(m, seq), tok.type_of[seq[1:]]
        assert df.loc[p, "bits_pitch"] == pytest.approx(b[ty == PITCH].sum(), rel=1e-6)
        assert df.loc[p, "bits_total"] == pytest.approx(b.sum(), rel=1e-6)


def test_stride_scoring_integration(tok, tmp_path):
    st = _store(tmp_path / "s", LENGTHS, seed=2)
    torch.manual_seed(1)
    m = BigramModel()
    df, tk = evaluate_pieces(m, st, st.ids("val"), tok, seq_len=16, stride=8, micro_bs=3, per_token=True)
    for p in range(len(LENGTHS)):
        seq = st.get(p).astype(np.int64)
        rows = tk[tk["piece_id"] == p].sort_values("abs_index")
        assert len(rows) == max(0, len(seq) - 1)  # each target scored exactly once
        assert rows["abs_index"].tolist() == list(range(1, len(seq)))
        if len(seq) >= 2:
            np.testing.assert_array_equal(rows["target"].to_numpy(), seq[1:])
            np.testing.assert_allclose(rows["bits"].to_numpy(), _bigram_bits(m, seq), rtol=1e-5)


def test_per_token_alignment(tok, tmp_path):
    st = _store(tmp_path / "s", LENGTHS, seed=3)
    torch.manual_seed(2)
    df, tk = evaluate_pieces(BigramModel(), st, st.ids("val"), tok, seq_len=16, stride=8, micro_bs=2, per_token=True)
    assert list(tk.columns) == ["piece_id", "abs_index", "target", "bits"]
    sums = tk.groupby("piece_id")["bits"].sum()
    for p, row in df.set_index("piece_id").iterrows():
        assert sums.get(p, 0.0) == pytest.approx(row["bits_total"], rel=1e-9)
        idx = tk.loc[tk["piece_id"] == p, "abs_index"]
        assert idx.is_unique
        assert set(idx) == set(range(1, len(st.get(p))))


def test_piece_subset_and_real_models(tok, tmp_path):
    """piece_id is the store row position (P11), also for a subset; GPT (r=None) and LoopedLM (r) both run."""
    st = _store(tmp_path / "s", LENGTHS, seed=4)
    small = dict(d=64, n_heads=1, d_ff=128, ctx=16)
    gpt = build_model(ModelConfig(arch="gpt", n_layers=1, **small)).eval()
    lm = build_model(ModelConfig(arch="looped", prelude=1, core=1, coda=1, adapter_init="random", **small)).eval()
    sub = np.array([3, 5])
    dg = evaluate_pieces(gpt, st, sub, tok, seq_len=16, stride=8)
    d1 = evaluate_pieces(lm, st, sub, tok, r=1, seq_len=16, stride=8)
    d3 = evaluate_pieces(lm, st, sub, tok, r=3, seq_len=16, stride=8)
    for d in (dg, d1, d3):
        assert d["piece_id"].tolist() == [3, 5]
        assert np.isfinite(d["bits_total"]).all() and (d["bits_total"] > 0).all()
    assert not np.allclose(d1["bits_total"], d3["bits_total"])


def test_evaluate_script_guard(tok_path, tmp_path, monkeypatch, capsys):
    """Review Focus 5: a test split before the preregistration exits 1 and writes nothing."""
    results = tmp_path / "results"
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    data = tmp_path / "corpus"
    _store(data / "pijama" / "tokens", [30, 30, 30], splits=["train", "val", "test"])
    _store(data / "jtd" / "tokens", [30], splits=["x"])
    run = tmp_path / "runs" / "X"
    run.mkdir(parents=True)
    small = dict(d=64, n_heads=1, d_ff=128, ctx=16)
    _save_ckpt(run / "final.pt", build_model(ModelConfig(arch="gpt", n_layers=1, **small)))
    ev = _load_script("evaluate")
    common = ["--run", str(run), "--data", str(data), "--seq-len", "16", "--stride", "8", "--tokenizer", str(tok_path)]
    for split in ("test", "test_title_disjoint", "jtd_eval"):
        assert ev.main([*common, "--split", split]) == 1
        assert "bloqueado" in capsys.readouterr().err
        assert not (run / "eval").exists()
    assert sorted(p.name for p in run.iterdir()) == ["final.pt"]
    # positive control: once the preregistration exists, the same call evaluates the test split
    results.mkdir()
    (results / "prereg.md").write_text("prereg\n")
    (results / "prereg.sha256").write_text(hashlib.sha256(b"prereg\n").hexdigest() + "  prereg.md\n")
    assert ev.main([*common, "--split", "test"]) == 0
    assert pd.read_parquet(run / "eval" / "test.parquet")["piece_id"].tolist() == [2]


@pytest.mark.parametrize("mark", ["DIVERGED", "SPIKE"])
def test_evaluate_script_refuses_failed_run(mark, tok_path, tmp_path, monkeypatch, capsys):
    """M7: a run marked DIVERGED/SPIKE is never evaluated; the message names the resolve_run target."""
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    data = tmp_path / "corpus"
    _store(data / "pijama" / "tokens", [30, 30], splits=["train", "val"])
    runs = tmp_path / "runs"
    run = runs / "pre_L4"
    run.mkdir(parents=True)
    small = dict(d=64, n_heads=1, d_ff=128, ctx=16)
    _save_ckpt(run / "final.pt", build_model(ModelConfig(arch="gpt", n_layers=1, **small)))
    (run / mark).write_text("x\n")
    ev = _load_script("evaluate")
    argv = ["--run", str(run), "--split", "val", "--data", str(data), "--seq-len", "16", "--stride", "8",
            "--tokenizer", str(tok_path)]
    assert ev.main(argv) == 1
    err = capsys.readouterr().err
    assert mark in err and "pre_L4_lr2" in err and "not DONE" in err
    assert not (run / "eval").exists()
    (runs / "pre_L4_lr2").mkdir()
    (runs / "pre_L4_lr2" / "DONE").write_text("x\n")
    assert ev.main(argv) == 1
    err = capsys.readouterr().err
    assert f"--run {runs / 'pre_L4_lr2'}" in err and not (run / "eval").exists()


def _save_ckpt(path, model):
    torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(model.cfg)}, path)


def test_evaluate_script_writes(tok, tok_path, tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "RESULTS_DIR", tmp_path / "results")
    data = tmp_path / "corpus"
    _store(data / "pijama" / "tokens", [40, 25, 30, 18], splits=["train", "val", "val", "train"])
    small = dict(d=64, n_heads=1, d_ff=128, ctx=16)
    ev = _load_script("evaluate")
    g, lp = tmp_path / "runs" / "G", tmp_path / "runs" / "L"
    g.mkdir(parents=True)
    lp.mkdir(parents=True)
    _save_ckpt(g / "final.pt", build_model(ModelConfig(arch="gpt", n_layers=1, **small)))
    _save_ckpt(lp / "best.pt", build_model(ModelConfig(arch="looped", prelude=1, core=1, coda=1, **small)))
    common = ["--split", "val", "--data", str(data), "--seq-len", "16", "--stride", "8", "--tokenizer", str(tok_path)]
    assert ev.main(["--run", str(g), *common, "--per-token", "--ngram"]) == 0
    assert ev.main(["--run", str(lp), "--ckpt", "best", *common, "--r", "1,2"]) == 0
    names = sorted(p.name for p in (g / "eval").iterdir())  # P21: GPT files carry no r suffix
    assert names == sorted(["val.parquet", "val.json", "val_tokens.parquet", "val_unigram.parquet",
                            "val_unigram.json", "val_kn4.parquet", "val_kn4.json"])
    assert sorted(p.name for p in (lp / "eval").iterdir()) == sorted(
        ["val_r1.parquet", "val_r1.json", "val_r2.parquet", "val_r2.json"])
    df = pd.read_parquet(g / "eval" / "val.parquet")
    assert df["piece_id"].tolist() == [1, 2]
    js = json.loads((lp / "eval" / "val_r2.json").read_text())
    assert js["r"] == 2 and js["split"] == "val" and np.isfinite(js["bpn"])
    tk = pd.read_parquet(g / "eval" / "val_tokens.parquet")
    assert len(tk) == 24 + 29


def _toy_corpus(n_pieces=30, seed=0):
    """Repetitive pieces: a few fixed 8-token motifs, with occasional random substitutions."""
    rng = np.random.default_rng(seed)
    motifs = [rng.integers(3, V, 8) for _ in range(4)]
    out = []
    for _ in range(n_pieces):
        seq = np.concatenate([motifs[k] for k in rng.integers(0, 4, 20)])
        flip = rng.random(len(seq)) < 0.05
        seq[flip] = rng.integers(3, V, flip.sum())
        out.append(np.concatenate([[1], seq, [2]]).astype(np.int64))
    return out


def test_kn_normalizes(tok):
    train = _toy_corpus(seed=0)
    kn = KneserNey4(V).fit(iter(train))
    uni = UnigramByType(tok.type_of).fit(iter(train))
    rng = np.random.default_rng(5)
    for _ in range(5):
        piece = train[int(rng.integers(len(train)))]
        t = int(rng.integers(1, len(piece)))
        ctx = piece[max(0, t - int(rng.integers(1, 5))):t]
        for model in (kn, uni):
            p = model.dist(ctx)
            assert p.shape == (V,) and (p > 0).all()
            assert p.sum() == pytest.approx(1.0, abs=1e-6)
    p = kn.dist(np.array([7, 9, 11, 13]))  # unseen context backs off to the uniform-interpolated unigram
    assert p.sum() == pytest.approx(1.0, abs=1e-6)
    test = _toy_corpus(n_pieces=35, seed=0)[30:]  # same motifs, new draws
    kb = np.concatenate([kn.bits(x) for x in test])
    ub = np.concatenate([uni.bits(x) for x in test])
    assert len(kb) == sum(len(x) - 1 for x in test)
    assert kb.mean() < 0.5 * ub.mean()
    # bits() agrees with dist() on the history it sees
    x = test[0]
    for t in (1, 2, 3, 4, 10):
        assert kn.bits(x)[t - 1] == pytest.approx(-np.log2(kn.dist(x[max(0, t - 3):t])[x[t]]), rel=1e-9)
        assert uni.bits(x)[t - 1] == pytest.approx(-np.log2(uni.dist(x[:t])[x[t]]), rel=1e-9)
