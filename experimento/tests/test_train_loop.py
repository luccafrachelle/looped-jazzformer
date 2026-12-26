import dataclasses
import hashlib
import math

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from jazzloop import train_loop
from jazzloop.config import RunConfig, load_config
from jazzloop.corpus import NoteStore, TokenStore
from jazzloop.model import ModelConfig, build_model
from jazzloop.notes import NOTE_DTYPE, quantize
from jazzloop.train_loop import DivergenceMonitor, branch_lr, param_groups, wsd_lr

SEQ = 64


def train(cfg, run_dir, **kw):
    kw.setdefault("device", "cpu")  # CPU tests stay on CPU even when a GPU is present
    return train_loop.train(cfg, run_dir, **kw)


# ---------------------------------------------------------------- fixtures

def _piece(n, seed):
    rng = np.random.default_rng(seed)
    a = np.zeros(n, dtype=NOTE_DTYPE)
    a["onset_ms"] = np.cumsum(rng.integers(20, 300, n))
    a["onset_ms"] -= a["onset_ms"][0]
    a["dur_ms"] = rng.integers(50, 800, n)
    a["pitch"] = rng.integers(40, 90, n)
    a["vel"] = rng.integers(30, 110, n)
    return a


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory, tok):
    """Tiny corpora: PiJAMA notes + tokens (8 train, 3 val, 1 short train piece) and an Aria token store."""
    d = tmp_path_factory.mktemp("data")
    sizes = [45, 50, 40, 55, 48, 52, 44, 47] + [40, 45, 50] + [12]
    splits = ["train"] * 8 + ["val"] * 3 + ["train"]
    notes = [_piece(n, i) for i, n in enumerate(sizes)]
    ids = [np.concatenate([[tok.bos], tok.encode(tok.snap(quantize(n))), [tok.eos]]).astype(np.int64)
           for n in notes]
    pieces = pd.DataFrame({"split": splits, "group": [f"album{i % 4}" for i in range(len(sizes))],
                           "seconds": [float(n["onset_ms"][-1]) / 1000 + 1 for n in notes]})
    NoteStore.write(d / "pijama" / "notes", pieces, notes)
    TokenStore.write(d / "pijama" / "tokens", ids, pieces)
    rng = np.random.default_rng(0)
    alen = [700, 900, 650, 800, 1000, 300, 400]
    aids = [rng.integers(3, tok.vocab_size, n) for n in alen]
    apieces = pd.DataFrame({"split": ["train"] * 5 + ["aria_val"] * 2, "in_pool": [True] * 5 + [False] * 2,
                            "file_id": [f"f{i}" for i in range(len(alen))]})
    TokenStore.write(d / "aria", aids, apieces)
    tok.tsd.save(d / "tok.json")
    return d


def looped_cfg(**kw):
    base = dict(arch="looped", d=64, n_heads=1, d_ff=128, ctx=SEQ, prelude=1, core=1, coda=1, r_mode="pln",
                r_mean=2.5, r_sigma=0.5, r_cap=4, bptt_max=3, init_depth=3)
    return ModelConfig(**{**base, **kw})


def gpt_cfg(**kw):
    return ModelConfig(**{**dict(arch="gpt", d=64, n_heads=1, d_ff=128, ctx=SEQ, n_layers=2, init_depth=2), **kw})


def run_cfg(data_dir, regime, model=None, **kw):
    base = dict(name=f"t_{regime}", regime=regime, model=model or looped_cfg(), lr=3e-3, warmup_steps=2,
                micro_bs=2, accum=2, seq_len=SEQ, compile=False, data_workers=0, ckpt_every=1000,
                data_dir=str(data_dir), tokenizer=str(data_dir / "tok.json"))
    if regime in ("ft", "scr"):
        base.update(train_set="pijama", augment=True, branch_epochs=[1, 2, 4])
    else:
        base.update(train_set="aria", total_tokens=12 * 2 * 2 * SEQ, val_sets=[],
                    final_dtype="fp32" if regime == "pre" else "bf16")
    base.update(kw)
    return RunConfig(**base)


def save_init(path, mcfg, seed=0):
    torch.manual_seed(seed)
    m = build_model(mcfg)
    torch.save({"model": m.state_dict(), "model_cfg": dataclasses.asdict(mcfg)}, path)
    return path


def fake_eval(values=None, snaps=None, recur=None):
    """Replacement for train_loop.eval_bpn. ``values``: successive pijama_val bpns; ``recur``: bpn by r."""
    it = iter(values or [])

    def f(model, vs, r, stride, micro_bs, seq_len):
        if vs.name == "pijama_val" and values is not None:
            if snaps is not None:
                snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return next(it)
        if recur is not None and vs.name == "aria_val":
            return recur[r]
        return 5.0
    return f


def read_log(run_dir):
    return pd.read_csv(run_dir / "log.csv")


# ---------------------------------------------------------------- schedules and optimizer groups

def test_wsd_lr():
    total, warm, peak = 1000, 100, 1e-3
    assert wsd_lr(0, total, warm, peak, 0.2) == 0.0
    assert wsd_lr(50, total, warm, peak, 0.2) == pytest.approx(peak / 2)
    assert wsd_lr(100, total, warm, peak, 0.2) == pytest.approx(peak)
    assert wsd_lr(500, total, warm, peak, 0.2) == pytest.approx(peak)
    assert wsd_lr(800, total, warm, peak, 0.2) == pytest.approx(peak)  # decay starts at 80 %
    assert wsd_lr(900, total, warm, peak, 0.2) == pytest.approx(peak / 2)
    lrs = [wsd_lr(s, total, warm, peak, 0.2) for s in range(800, 1001)]
    assert np.allclose(np.diff(lrs), -peak / 200)  # linear
    assert wsd_lr(1000, total, warm, peak, 0.2) == pytest.approx(0.0, abs=1e-15)


def test_branch_lr():
    warm, peak = 100, 1e-3
    assert branch_lr(0, None, 0, warm, peak) == 0.0
    assert branch_lr(50, None, 0, warm, peak) == pytest.approx(peak / 2)
    assert branch_lr(100, None, 0, warm, peak) == pytest.approx(peak)
    assert branch_lr(5000, None, 0, warm, peak) == pytest.approx(peak)  # constant
    b, L = 320, 64
    assert branch_lr(b, b, L, warm, peak) == pytest.approx(peak)
    assert branch_lr(b + 32, b, L, warm, peak) == pytest.approx(peak / 2)
    lrs = [branch_lr(s, b, L, warm, peak) for s in range(b, b + L + 1)]
    assert np.allclose(np.diff(lrs), -peak / L)
    assert branch_lr(b + L, b, L, warm, peak) == pytest.approx(0.0, abs=1e-15)


def test_param_groups():
    for mcfg in (gpt_cfg(), looped_cfg()):
        m = build_model(mcfg)
        groups = param_groups(m, 0.1)
        by_id = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
        assert len(by_id) == sum(1 for _ in m.parameters())  # every parameter exactly once
        assert by_id[id(m.emb.weight)] == 0.0
        for name, mod in m.named_modules():
            if isinstance(mod, torch.nn.RMSNorm):
                assert by_id[id(mod.weight)] == 0.0, name
            if isinstance(mod, torch.nn.Linear):
                assert by_id[id(mod.weight)] == 0.1, name
        if mcfg.arch == "looped":
            assert by_id[id(m.adapter.weight)] == 0.1


# ---------------------------------------------------------------- training behaviour

def test_overfit_tiny(data_dir, tmp_path):
    steps = 300
    cfg = run_cfg(data_dir, "smoke", model=gpt_cfg(), train_set="pijama", piece_ids=[11], augment=False,
                  lr=3e-3, warmup_steps=20, total_tokens=steps * 2 * 2 * SEQ, val_sets=[])
    res = train(cfg, tmp_path / "run")
    assert res["status"] == "DONE" and res["exit_code"] == 0
    log = read_log(tmp_path / "run")
    assert len(log) == steps and log["step"].tolist() == list(range(steps))
    assert log["loss"].iloc[0] > 3.0
    assert log["loss"].iloc[-10:].mean() < 0.1


def test_branch_stop_rule(data_dir, tmp_path, monkeypatch):
    # stops after the 3rd branch: 2.95 > 2.9 * 1.002, so the epoch-16 branch never runs
    snaps = []
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval([3.0, 2.9, 2.95, 2.8], snaps))
    cfg = run_cfg(data_dir, "scr", branch_epochs=[2, 4, 8, 16], train_subset_tokens=500, augment=False)
    res = train(cfg, tmp_path / "a")
    assert res["status"] == "DONE"
    br = pd.read_csv(tmp_path / "a" / "branches.csv")
    assert br["b_epoch"].tolist() == [2, 4, 8]
    assert br["val_bpn"].tolist() == [3.0, 2.9, 2.95]
    assert br["train_bpn"].notna().all()  # scr also evaluates the train subset
    spe = res["steps_per_epoch"]
    assert br["b_step"].tolist() == [round(b * spe) for b in (2, 4, 8)]
    assert br["branch_len"].tolist() == [round(0.2 * round(b * spe)) for b in (2, 4, 8)]
    best = torch.load(tmp_path / "a" / "best.pt", weights_only=True)
    assert set(best) == {"model", "model_cfg"}
    for k, v in best["model"].items():
        assert v.dtype == torch.bfloat16
        assert torch.equal(v, snaps[1][k].to(torch.bfloat16)), k  # end of the epoch-4 branch
    log = read_log(tmp_path / "a")
    assert "branch16" not in set(log["phase"])
    assert log["step"][log["phase"] == "const"].max() == br["b_step"].iloc[-1] - 1

    # 2.904 is within 0.2 % of 2.9: the epoch-16 branch runs and becomes best.pt
    snaps = []
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval([3.0, 2.9, 2.904, 2.8], snaps))
    res = train(cfg, tmp_path / "b")
    br = pd.read_csv(tmp_path / "b" / "branches.csv")
    assert br["b_epoch"].tolist() == [2, 4, 8, 16] and res["best_bpn"] == 2.8
    best = torch.load(tmp_path / "b" / "best.pt", weights_only=True)
    assert all(torch.equal(v, snaps[3][k].to(torch.bfloat16)) for k, v in best["model"].items())


def test_branch_restores_constant_phase(data_dir, tmp_path, monkeypatch):
    """The constant phase after a branch continues exactly as if the branch had not run."""
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval([3.0, 2.9, 2.8]))
    cfg = run_cfg(data_dir, "ft", init_from=str(save_init(tmp_path / "init.pt", looped_cfg())), augment=False)
    train(cfg, tmp_path / "a")
    log = read_log(tmp_path / "a")
    const = log[log["phase"] == "const"]
    assert const["step"].tolist() == list(range(len(const)))  # no step repeated or skipped
    for b_epoch in (1, 2):
        br = log[log["phase"] == f"branch{b_epoch}"]
        b = br["step"].iloc[0]
        assert br["lr"].iloc[0] == pytest.approx(cfg.lr)
        # the branch sees the same batches and r as the constant phase from b on
        c = const.set_index("step").loc[br["step"]]
        assert (c["r"].to_numpy() == br["r"].to_numpy()).all()
        assert c["loss"].iloc[0] == pytest.approx(br["loss"].iloc[0], rel=1e-6)
        assert (const["step"] == b).sum() == 1


def test_norecur_alert(data_dir, tmp_path, monkeypatch):
    # r=1 within 0.5 % of r=4 at every slow eval; the 25 % gate makes the first alertable pair steps 4 and 6
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval(recur={1: 3.01, 4: 3.0, 8: 2.99}))
    cfg = run_cfg(data_dir, "pre", total_tokens=16 * 2 * 2 * SEQ, eval_every_steps=2, slow_eval_every=1,
                  val_sets=["aria_val", "pijama_val"], keep_decay_start=True, final_dtype="fp32")
    res = train(cfg, tmp_path / "run")
    assert res["status"] == "DONE"
    lines = (tmp_path / "run" / "ALERT_NORECUR").read_text().strip().splitlines()
    assert len(lines) == 1 and "step 6" in lines[0]
    val = pd.read_csv(tmp_path / "run" / "val.csv")
    fin = val[val["phase"] == "final"]
    assert set(zip(fin["set"], fin["r"])) == {("aria_val", 1), ("aria_val", 4), ("aria_val", 8), ("pijama_val", 4)}
    assert (fin["step"] == 16).all()


def test_norecur_alert_not_duplicated_on_resume(data_dir, tmp_path, monkeypatch):
    # alert at step 6, kill at step 7, last checkpoint at step 4: the resumed run re-detects it at step 6
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval(recur={1: 3.01, 4: 3.0, 8: 2.99}))
    cfg = run_cfg(data_dir, "pre", total_tokens=16 * 2 * 2 * SEQ, eval_every_steps=2, slow_eval_every=1,
                  val_sets=["aria_val"], ckpt_every=4)
    assert train(cfg, tmp_path / "run", _stop_after=8)["status"] == "KILLED"
    assert torch.load(tmp_path / "run" / "ckpt" / "last.pt", weights_only=True)["state"]["step"] == 4
    assert len((tmp_path / "run" / "ALERT_NORECUR").read_text().strip().splitlines()) == 1
    assert train(cfg, tmp_path / "run")["status"] == "DONE"
    assert len((tmp_path / "run" / "ALERT_NORECUR").read_text().strip().splitlines()) == 1


def test_norecur_not_raised_when_recurrence_helps(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval(recur={1: 3.2, 4: 3.0, 8: 2.95}))
    cfg = run_cfg(data_dir, "pre", total_tokens=8 * 2 * 2 * SEQ, eval_every_steps=2, slow_eval_every=1,
                  val_sets=["aria_val"])
    assert train(cfg, tmp_path / "run")["status"] == "DONE"
    assert not (tmp_path / "run" / "ALERT_NORECUR").exists()


def test_sweep_validation_cadence(data_dir, tmp_path, monkeypatch):
    calls = []

    def f(model, vs, r, stride, micro_bs, seq_len):
        calls.append((vs.name, r, stride))
        return 4.0
    monkeypatch.setattr(train_loop, "eval_bpn", f)
    cfg = run_cfg(data_dir, "sweep", total_tokens=9 * 2 * 2 * SEQ, eval_every_steps=2, slow_eval_every=2,
                  val_sets=["aria_val", "pijama_val"])
    train(cfg, tmp_path / "run")
    val = pd.read_csv(tmp_path / "run" / "val.csv")
    assert all(s == SEQ for _, _, s in calls)  # non-overlapping windows
    fast = val[val["phase"] == "fast"]
    slow = val[val["phase"] == "slow"]
    assert fast["step"].tolist() == [2, 6] and set(fast["r"]) == {4}
    assert sorted(set(slow["step"])) == [4, 8]
    assert set(val[val["phase"] == "final"]["step"]) == {9}


def test_nan_marks_diverged(data_dir, tmp_path, monkeypatch):
    orig, n = train_loop.lm_loss, {"calls": 0}

    def poisoned(*a, **k):
        n["calls"] += 1
        out = orig(*a, **k)
        return out * float("nan") if n["calls"] > 5 * 2 else out  # NaN from step 5 on (warmup is 2)
    monkeypatch.setattr(train_loop, "lm_loss", poisoned)
    res = train(run_cfg(data_dir, "pre"), tmp_path / "run")
    assert res["status"] == "DIVERGED" and res["exit_code"] == 3
    mark = (tmp_path / "run" / "DIVERGED").read_text()
    assert "step 5" in mark and "nan" in mark.lower()
    assert not (tmp_path / "run" / "DONE").exists() and not (tmp_path / "run" / "final.pt").exists()
    # a run that already diverged is not trained again
    assert train(run_cfg(data_dir, "pre"), tmp_path / "run")["exit_code"] == 3


def test_nan_in_warmup_is_not_marked():
    mon = DivergenceMonitor(warmup=10)
    assert mon.update(3, float("nan")) is None
    assert mon.update(10, float("inf"))[0] == "DIVERGED"


def test_spike_rule():
    def run(trace):
        mon = DivergenceMonitor(warmup=0)
        for s, x in enumerate(trace):
            ev = mon.update(s, x)
            if ev is not None:
                return s, ev
        return None

    flat = [2.0] * 1000
    recovers = flat + [5.0] * 30 + [2.0] * 2000
    assert run(recovers) is None
    # the EMA crosses back under 1.1x within 300 steps of the spike
    mon = DivergenceMonitor(warmup=0)
    for s, x in enumerate(recovers):
        mon.update(s, x)
        if s == 1000:
            assert mon.spike_start == 1000
        if s == 1300:
            assert mon.spike_start is None
    stuck = flat + [4.5] * 1000
    s, ev = run(stuck)
    assert ev[0] == "SPIKE" and s == 1500
    # an isolated outlier opens a spike that never lifts the EMA past 1.1x: no mark
    assert run(flat + [9.0] + [2.0] * 1000) is None
    # a step up that the EMA follows slowly is still caught (the spike is not closed before the EMA rises)
    s, ev = run(flat + [4.1] * 1000)
    assert ev[0] == "SPIKE" and s == 1500


def test_retention(data_dir, tmp_path):
    cfg = run_cfg(data_dir, "pre", keep_decay_start=True, final_dtype="fp32", ckpt_every=4)
    res = train(cfg, tmp_path / "pre")
    d = tmp_path / "pre"
    assert res["status"] == "DONE" and (d / "DONE").exists()
    assert not (d / "ckpt" / "last.pt").exists()
    ds = torch.load(d / "ckpt" / "decay_start.pt", weights_only=True)
    assert {"model", "model_cfg", "optimizer", "state", "rng"} <= set(ds)
    assert ds["state"]["step"] == round(12 * 0.8)
    fin = torch.load(d / "final.pt", weights_only=True)
    assert set(fin) == {"model", "model_cfg"}
    assert all(v.dtype == torch.float32 for v in fin["model"].values())
    assert ModelConfig(**fin["model_cfg"]) == cfg.model
    for name in ("log.csv", "config.yaml"):
        assert (d / name).exists()
    stored = yaml.safe_load((d / "config.yaml").read_text())
    assert stored["regime"] == "pre" and "env" in stored

    cfg = run_cfg(data_dir, "ft", init_from=str(d / "final.pt"), ckpt_every=4, branch_epochs=[1, 2])
    res = train(cfg, tmp_path / "ft")
    f = tmp_path / "ft"
    assert res["status"] == "DONE"
    assert not (f / "ckpt" / "last.pt").exists() and not (f / "ckpt" / "branch_base.pt").exists()
    assert not (f / "final.pt").exists()
    best = torch.load(f / "best.pt", weights_only=True)
    assert set(best) == {"model", "model_cfg"}
    assert all(v.dtype == torch.bfloat16 for v in best["model"].values())
    assert len(pd.read_csv(f / "branches.csv")) >= 1


def test_ft_starts_from_init(data_dir, tmp_path, monkeypatch):
    init = save_init(tmp_path / "init.pt", looped_cfg(), seed=5)
    seen = {}
    orig = train_loop._fresh_model

    def spy(cfg, device):
        m = orig(cfg, device)
        seen.update({k: v.clone() for k, v in m.state_dict().items()})
        return m
    monkeypatch.setattr(train_loop, "_fresh_model", spy)
    monkeypatch.setattr(train_loop, "eval_bpn", fake_eval([3.0]))
    train(run_cfg(data_dir, "ft", init_from=str(init), branch_epochs=[1]), tmp_path / "run")
    ref = torch.load(init, weights_only=True)["model"]
    assert all(torch.equal(seen[k], v) for k, v in ref.items())


def test_scr_init_uses_seed(data_dir, tmp_path):
    """P19: scr seeds the init with `seed`, the WSD regimes with `model_seed`."""
    a = train_loop._fresh_model(run_cfg(data_dir, "scr", seed=0, model_seed=7), "cpu").state_dict()
    b = train_loop._fresh_model(run_cfg(data_dir, "scr", seed=1, model_seed=7), "cpu").state_dict()
    c = train_loop._fresh_model(run_cfg(data_dir, "scr", seed=1, model_seed=0), "cpu").state_dict()
    p = train_loop._fresh_model(run_cfg(data_dir, "pre", seed=1, model_seed=0), "cpu").state_dict()
    q = train_loop._fresh_model(run_cfg(data_dir, "pre", seed=0, model_seed=0), "cpu").state_dict()
    k = "emb.weight"
    assert not torch.equal(a[k], b[k]) and torch.equal(b[k], c[k])
    assert torch.equal(p[k], q[k])


def _kill_and_resume(cfg, run_dir, kill_after):
    res = train(cfg, run_dir, _stop_after=kill_after)
    assert res["status"] == "KILLED"
    return train(cfg, run_dir)


def test_resume_equivalence_cpu(data_dir, tmp_path):
    """CPU version of Review Focus 4 on a WSD run with dropout and Lr depth sampling."""
    cfg = run_cfg(data_dir, "pre", model=looped_cfg(dropout=0.1), ckpt_every=3, total_tokens=10 * 2 * 2 * SEQ)
    train(cfg, tmp_path / "a")
    _kill_and_resume(cfg, tmp_path / "b", kill_after=5)
    la, lb = read_log(tmp_path / "a"), read_log(tmp_path / "b")
    assert la["step"].tolist() == lb["step"].tolist() == list(range(10))
    assert (la["r"] == lb["r"]).all()
    np.testing.assert_allclose(la["loss"], lb["loss"], rtol=1e-5)
    fa = torch.load(tmp_path / "a" / "final.pt", weights_only=True)["model"]
    fb = torch.load(tmp_path / "b" / "final.pt", weights_only=True)["model"]
    assert all(torch.allclose(fa[k].float(), fb[k].float(), rtol=1e-3, atol=1e-5) for k in fa)


def _check_branch_resume(cfg, tmp_path, device):
    """Straight run vs kill in the constant phase and kill mid-branch (after a mid-branch checkpoint), then
    resume: same steps, phases, r, losses and branches.csv (Review Focus 4)."""
    train(cfg, tmp_path / "a", device=device)
    br_a = pd.read_csv(tmp_path / "a" / "branches.csv")
    assert len(br_a) == 3
    spe = int(br_a["b_step"].iloc[0])
    b3, l3 = int(br_a["b_step"].iloc[2]), int(br_a["branch_len"].iloc[2])
    assert l3 >= 3
    n_before_b3 = b3 + int(br_a["branch_len"].iloc[:2].sum())  # optimizer steps executed before branch 3
    kills = {"const": spe + 4, "branch": n_before_b3 + l3 - 1}
    for kind, k in kills.items():
        d = tmp_path / kind
        res = train(cfg, d, _stop_after=k, device=device)
        assert res["status"] == "KILLED"
        ck = torch.load(d / "ckpt" / "last.pt", weights_only=True)
        if kind == "branch":
            assert ck["state"]["in_branch"], "the kill must land after a mid-branch checkpoint"
        else:
            assert not ck["state"]["in_branch"]
        train(cfg, d, device=device)
        la, lb = read_log(tmp_path / "a"), read_log(d)
        assert la["step"].tolist() == lb["step"].tolist() and la["phase"].tolist() == lb["phase"].tolist()
        assert (la["r"] == lb["r"]).all()
        np.testing.assert_allclose(la["loss"], lb["loss"], rtol=1e-4)
        br_b = pd.read_csv(d / "branches.csv")
        assert br_a.drop(columns=["val_bpn"]).equals(br_b.drop(columns=["val_bpn"]))
        np.testing.assert_allclose(br_a["val_bpn"], br_b["val_bpn"], rtol=1e-4)
        assert (d / "DONE").exists()


def test_resume_equivalence_branches_cpu(data_dir, tmp_path):
    """JazzWindows path with CPU dropout: the loader's base-seed draw must not shift the resumed RNG stream."""
    cfg = run_cfg(data_dir, "scr", model=looped_cfg(dropout=0.1), ckpt_every=3, branch_tol=10.0,
                  data_workers=0, branch_epochs=[1, 2, 4])
    _check_branch_resume(cfg, tmp_path, "cpu")


@pytest.mark.gpu
# DataLoader workers fork a process that already runs CUDA threads; they only tokenize notes (no CUDA in them)
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_resume_equivalence(data_dir, tmp_path):
    init = save_init(tmp_path / "init.pt", looped_cfg())
    cfg = run_cfg(data_dir, "ft", model=looped_cfg(dropout=0.1), init_from=str(init), ckpt_every=3,
                  branch_tol=10.0, data_workers=2, branch_epochs=[1, 2, 4], compile=True)
    _check_branch_resume(cfg, tmp_path, "cuda")


def test_disk_guard(data_dir, tmp_path, monkeypatch):
    cfg = run_cfg(data_dir, "pre", ckpt_every=2)
    d = tmp_path / "run"
    assert train(cfg, d, _stop_after=3)["status"] == "KILLED"
    last = d / "ckpt" / "last.pt"
    before = hashlib.sha256(last.read_bytes()).hexdigest()
    usage = type("U", (), {"total": 100e9, "used": 91e9, "free": 9e9})
    monkeypatch.setattr(train_loop.shutil, "disk_usage", lambda p: usage)
    res = train(cfg, d)
    assert res["status"] == "DISKFULL" and res["exit_code"] == 4
    assert (d / "DISKFULL").exists()
    assert hashlib.sha256(last.read_bytes()).hexdigest() == before
    assert not (d / "DONE").exists()
    # with space again the run resumes and finishes; the stale DISKFULL mark goes away
    monkeypatch.undo()
    res = train(cfg, d)
    assert res["status"] == "DONE" and not (d / "DISKFULL").exists()


# ---------------------------------------------------------------- config loading

def _write_yaml(path, d):
    path.write_text(yaml.safe_dump(d))
    return path


def test_load_config_merges_base(tmp_path):
    p = _write_yaml(tmp_path / "sweep_G8_lr4e-4.yaml",
                    {"regime": "sweep", "model": {"arch": "gpt"}, "lr": 4e-4, "warmup_steps": 150,
                     "total_tokens": 200_000_000})
    cfg = load_config(p)
    assert cfg.name == "sweep_G8_lr4e-4" and cfg.model.d == 768 and cfg.model.arch == "gpt"
    assert cfg.micro_bs == 8 and cfg.accum == 8 and cfg.branch_tol == 0.002 and cfg.betas == (0.9, 0.95)
    assert cfg.val_sets == ["aria_val", "pijama_val"]
    with pytest.raises(ValueError, match="unknown"):
        load_config(_write_yaml(tmp_path / "x.yaml", {"regime": "sweep", "model": {"arch": "gpt"}, "lr": 1e-3,
                                                      "warmup_steps": 1, "total_tokens": 10, "lrr": 1}))
    with pytest.raises(ValueError, match="fp32"):
        load_config(_write_yaml(tmp_path / "pre.yaml", {"regime": "pre", "model": {"arch": "gpt"}, "lr": 1e-3,
                                                        "warmup_steps": 1, "total_tokens": 10}))
    with pytest.raises(ValueError, match="init_from"):
        load_config(_write_yaml(tmp_path / "ft.yaml", {"regime": "ft", "model": {"arch": "gpt"}, "lr": 1e-4,
                                                       "warmup_steps": 100, "branch_epochs": [1, 2, 4],
                                                       "train_set": "pijama"}))


def test_init_from_arch_mismatch(tmp_path):
    mcfg = dict(arch="looped", d=64, n_heads=1, d_ff=128, ctx=SEQ, prelude=1, core=1, coda=1)
    init = save_init(tmp_path / "final.pt", ModelConfig(**mcfg, core_norm="sandwich"))
    ft = {"regime": "ft", "lr": 1e-4, "warmup_steps": 100, "branch_epochs": [1, 2, 4], "train_set": "pijama",
          "init_from": str(init), "seq_len": SEQ}
    with pytest.raises(ValueError, match="core_norm"):
        load_config(_write_yaml(tmp_path / "a.yaml", {**ft, "model": {**mcfg, "core_norm": "pre"}}))
    # P18: dropout (and the depth sampler) are not architecture
    cfg = load_config(_write_yaml(tmp_path / "b.yaml",
                                  {**ft, "model": {**mcfg, "core_norm": "sandwich", "dropout": 0.1,
                                                   "r_mode": "pln"}}))
    assert cfg.model.dropout == 0.1


def test_train_script_exit_code(tmp_path, monkeypatch):
    import importlib.util

    from jazzloop import ROOT
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = _write_yaml(tmp_path / "pre_G8.yaml", {"regime": "pre", "model": {"arch": "gpt"}, "lr": 1e-3,
                                               "warmup_steps": 1, "total_tokens": 10, "final_dtype": "fp32"})
    got = {}

    def fake_train(cfg, run_dir):
        got.update(cfg=cfg, run_dir=run_dir)
        return {"status": "SPIKE", "exit_code": 3}
    monkeypatch.setattr(mod, "train", fake_train)
    monkeypatch.setattr(mod, "start_check", lambda regime: None)  # covered by test_train_start_check
    assert mod.main([str(p), "--runs", str(tmp_path / "runs")]) == 3
    assert got["run_dir"] == tmp_path / "runs" / "pre_G8" and got["cfg"].name == "pre_G8"
    assert math.isclose(got["cfg"].lr, 1e-3)


def _git(root, *args):
    import subprocess
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


def _train_script():
    import importlib.util

    from jazzloop import ROOT
    spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_start_check(tmp_path):
    """I2: a non-smoke run needs results/h5_mode.json committed and clean src/, scripts/, configs/."""
    from jazzloop import git_dirty
    mod = _train_script()
    root = tmp_path / "repo"
    for d in ("src", "scripts", "configs", "results"):
        (root / d).mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n")
    (root / "configs" / "base.yaml").write_text("lr: 1\n")
    _git(root, "init", "-q")
    _git(root, "add", "src", "configs")
    _git(root, "commit", "-qm", "init")
    mod.start_check("smoke", root)  # smoke runs are exempt
    with pytest.raises(mod.Refuse, match="h5_mode.json"):
        mod.start_check("sweep", root)
    (root / "results" / "h5_mode.json").write_text("{}\n")
    with pytest.raises(mod.Refuse, match="h5_mode.json"):  # present but never committed
        mod.start_check("pre", root)
    _git(root, "add", "results/h5_mode.json")
    _git(root, "commit", "-qm", "h5 mode")
    assert git_dirty(root) == []
    mod.start_check("pre", root)
    # generated configs are untracked until the preregistration commit: they do not count
    (root / "configs" / "pre_G8.yaml").write_text("lr: 2\n")
    mod.start_check("pre", root)
    for path, text in (("src/a.py", "x = 2\n"), ("configs/base.yaml", "lr: 3\n"), ("scripts/new.py", "y\n")):
        f = root / path
        old = f.read_text() if f.exists() else None
        f.write_text(text)
        assert git_dirty(root)
        with pytest.raises(mod.Refuse, match=path.split("/")[0]):
            mod.start_check("ft", root)
        mod.start_check("smoke", root)
        if old is None:
            f.unlink()
        else:
            f.write_text(old)
    mod.start_check("scr", root)
    assert git_dirty(tmp_path / "not_a_repo") is None


def test_train_script_refuses_before_training(tmp_path, monkeypatch, capsys):
    mod = _train_script()
    p = _write_yaml(tmp_path / "pre_G8.yaml", {"regime": "pre", "model": {"arch": "gpt"}, "lr": 1e-3,
                                               "warmup_steps": 1, "total_tokens": 10, "final_dtype": "fp32"})
    calls = []
    monkeypatch.setattr(mod, "train", lambda cfg, run_dir: calls.append(cfg))

    def refuse(regime):
        raise mod.Refuse("results/h5_mode.json was never committed")
    monkeypatch.setattr(mod, "start_check", refuse)
    assert mod.main([str(p), "--runs", str(tmp_path / "runs")]) == 1
    assert calls == [] and "h5_mode.json" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_env_info_records_git_dirty():
    from jazzloop import env_info, git_dirty
    info = env_info()
    d = git_dirty()
    assert info["git_dirty"] == (None if d is None else bool(d))
