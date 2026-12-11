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
from jazzloop.corpus import NoteStore, TokenStore
from jazzloop.exit_analysis import (H5_ANALYSIS_CHOICES, add_deciles, calibrate_tau, convergence_depth, covariates, exit_depth, fit_h5, h5_decision,
                                    hcdf_at, iterate_stats, matched_gap, piece_hcdf, placebo_h5, secondary_h5)
from jazzloop.model import ModelConfig, build_model
from jazzloop.notes import NOTE_DTYPE, quantize
from jazzloop.tokenizer import PITCH

ROOT = Path(__file__).resolve().parents[1]
V = 676


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- fixtures


def _random_notes(rng, n_notes):
    """Cleaned ms notes (NOTE_DTYPE) with chords (0-2 tick gaps), runs and silences."""
    gaps = rng.choice([0, 0, 1, 2, 8, 15, 25, 40, 80, 200], n_notes)
    gaps[0] = 0
    on = np.cumsum(gaps)
    n = np.zeros(n_notes, dtype=NOTE_DTYPE)
    n["onset_ms"] = on * 10
    n["dur_ms"] = rng.integers(5, 120, n_notes) * 10
    root = rng.integers(0, 12)
    n["pitch"] = [48 + (root + (i // 20) * 5 + rng.choice([0, 4, 7, 10, 14])) % 36 for i in range(n_notes)]
    n["vel"] = rng.integers(30, 110, n_notes)
    return n


def _corpus(d, tok, splits, n_notes=150, seed=0):
    """NoteStore + TokenStore (BOS + encode(snap(quantize)) + EOS) sharing row order, as build_jazz_corpus."""
    rng = np.random.default_rng(seed)
    notes, ids = [], []
    for _ in splits:
        n = _random_notes(rng, n_notes)
        notes.append(n)
        ids.append(np.concatenate([[tok.bos], tok.encode(tok.snap(quantize(n))), [tok.eos]]).astype(np.uint16))
    pieces = pd.DataFrame({"split": splits, "group": [f"album{i % 2}" for i in range(len(splits))],
                           "seconds": [60.0] * len(splits)})
    NoteStore.write(d / "notes", pieces, notes)
    TokenStore.write(d / "tokens", ids, pieces)
    return TokenStore(d / "tokens"), NoteStore(d / "notes")


class StepModel(nn.Module):
    """Looped stand-in: iteration i's logits are min(i, k) * w with k = input token % 8 + 1, so
    KL(p_i || p_{i-1}) > 0 iff i <= k: the exit depth at position t is max(2, k(x_t) + 1), capped at r_max."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(V, generator=torch.Generator().manual_seed(0)))

    def forward(self, ids, r, readout="last"):
        assert readout == "all"
        k = (ids % 8 + 1).float()[..., None]
        return [torch.minimum(k, torch.tensor(float(i))) * self.w for i in range(1, r + 1)]


def _expected_depth(prev_token, r_max):
    return np.minimum(np.maximum(2, prev_token % 8 + 2), r_max)


# ---------------------------------------------------------------- exit depth and tau


def test_exit_depth_basic():
    kl = np.array([[0.5, 0.1, 1e-4, 0.2],     # first below 1e-3 at i = 4
                   [1e-5, 0.3, 0.3, 0.3],     # i = 2
                   [0.5, 0.5, 0.5, 0.5],      # never -> r_max = 5
                   [0.5, 0.5, 0.5, 9e-4]])    # i = 5
    assert exit_depth(kl, 1e-3).tolist() == [4, 2, 5, 5]
    kl_final = np.array([[2.0, 1.0, 1e-4, 0.0, 0.0],
                         [1e-5, 0.1, 0.0, 0.0, 0.0],
                         [3.0, 2.0, 1.0, 0.5, 0.0]])
    assert convergence_depth(kl_final, 1e-3).tolist() == [3, 1, 5]


def test_attribution_shift(tok, tmp_path):
    store, notes = _corpus(tmp_path, tok, ["train", "val", "val"])
    model = StepModel()
    pids = store.ids("val")
    st = iterate_stats(model, store, pids, r_max=8, seq_len=64, stride=32, micro_bs=3)
    # every target 1..L-1 of every piece appears once
    assert len(st["target"]) == sum(len(store.get(int(p))) - 1 for p in pids)
    assert st["kl"].shape == (len(st["target"]), 7) and st["kl_final"].shape == (len(st["target"]), 8)
    for p in pids:
        seq = np.asarray(store.get(int(p))).astype(np.int64)
        sel = st["piece"] == p
        a = st["abs_index"][sel]
        assert (st["target"][sel] == seq[a]).all()
        assert (exit_depth(st["kl"][sel], 1e-6) == _expected_depth(seq[a - 1], 8)).all()
    g20 = pd.DataFrame({"piece_id": st["piece"], "abs_index": st["abs_index"], "target": st["target"],
                        "bits": np.arange(len(st["target"]), dtype=np.float64)})
    df = covariates(st, store, notes, tok, g20, tau=1e-6)
    assert len(df) == len(st["target"])
    for p in pids:
        seq = np.asarray(store.get(int(p))).astype(np.int64)
        rows = df[df["piece"] == p]
        a = rows["abs_index"].to_numpy()
        # the row of predicted token x_{t+1} carries the depth computed at position t (input x_t)
        assert (rows["e"].to_numpy() == _expected_depth(seq[a - 1], 8)).all()
        assert (rows["target"].to_numpy() == seq[a]).all()
        is_pitch = tok.type_of[seq[a]] == PITCH
        assert (rows["type"].to_numpy()[is_pitch] == "pitch").all()
    assert (df["g20_bits"].to_numpy() == g20["bits"].to_numpy()).all()
    assert set(df["group"]) == {"album1", "album0"}
    pitch = df[df["type"] == "pitch"]
    assert pitch[["hcdf", "density_2s", "polyphony", "register", "first_in_group", "n_in_group",
                  "post_silence"]].notna().all().all()
    assert pitch["chord_degree"].isin(["root", "third", "fifth", "seventh", "other_chord", "non_chord"]).all()
    assert (pitch["polyphony"] >= 1).all() and (pitch["n_in_group"] >= 1).all()
    # chord_done is defined exactly on the decisions that follow a Duration token (except the final EOS)
    prev_dur = np.concatenate([tok.type_of[np.asarray(store.get(int(p))).astype(np.int64)[
        df.loc[df["piece"] == p, "abs_index"].to_numpy() - 1]] == 4 for p in pids])
    assert (df["chord_done"].notna().to_numpy() == (prev_dur & (df["target"] != tok.eos).to_numpy())).all()


def test_calibrate_tau():
    rng = np.random.default_rng(0)
    kl = np.exp(rng.normal(-6, 2, (20_000, 15)) - 0.3 * np.arange(15))
    depths = [exit_depth(kl, t).mean() for t in (1e-5, 1e-4, 1e-3, 1e-2)]
    assert all(a > b for a, b in zip(depths, depths[1:]))
    tau = calibrate_tau(kl, target_mean=4.0)
    assert abs(exit_depth(kl, tau).mean() - 4.0) <= 0.05
    tau6 = calibrate_tau(kl, target_mean=6.0)
    assert tau6 < tau and abs(exit_depth(kl, tau6).mean() - 6.0) <= 0.05


def test_entropy_deciles(tok, tmp_path):
    store, notes = _corpus(tmp_path, tok, ["train", "val", "val", "val", "val"], n_notes=300, seed=1)
    pids = store.ids("val")
    st = iterate_stats(StepModel(), store, pids, r_max=4, seq_len=256, stride=128, micro_bs=2)
    rng = np.random.default_rng(0)
    st["ent"] = rng.gamma(2.0, 1.0, st["ent"].shape)  # continuous entropies (StepModel's take few values)
    st["nll"] = rng.gamma(2.0, 1.0, st["nll"].shape)
    df = covariates(st, store, notes, tok, pd.DataFrame(columns=["piece_id", "abs_index", "target", "bits"]),
                    tau=1e-3)
    for col in ("entropy_dec", "surprise_dec"):
        assert set(df[col].unique()) == set(range(10))
        share = df[col].value_counts(normalize=True)
        assert ((share > 0.08) & (share < 0.12)).all()
        for _, g in df.groupby("type"):  # deciles are taken within token type
            if len(g) >= 100:
                assert (g[col].value_counts(normalize=True) - 0.1).abs().max() < 0.02
    assert df["g20_bits"].isna().all()


# ---------------------------------------------------------------- H5 regression


def _h5_frame(coef, seed, n_albums=29, pieces=3, rows=200, slope_sd=0.0):
    """Synthetic Pitch-token frame: e = coef · z(hcdf) + entropy effects + piece effects (+ album random slopes)
    + noise, so the standardized coefficient fit_h5 estimates is coef / sd(e)."""
    rng = np.random.default_rng(seed)
    n = n_albums * pieces * rows
    piece = np.repeat(np.arange(n_albums * pieces), rows)
    album = piece // pieces
    hcdf = rng.normal(0, 1, n) + rng.normal(0, 0.5, n_albums * pieces)[piece]
    ent_dec = rng.integers(0, 10, n)
    noise = rng.normal(0, 0.9, n) + rng.normal(0, 1.0, n_albums * pieces)[piece]
    e = coef * (hcdf - hcdf.mean()) / hcdf.std() + 0.05 * ent_dec + rng.normal(0, slope_sd, n_albums)[album] * hcdf \
        + noise
    return pd.DataFrame({
        "type": "pitch", "e": e, "hcdf": hcdf, "g20_bits": rng.gamma(2, 1, n), "log_freq": rng.normal(0, 1, n),
        "pos": rng.integers(1, 2049, n), "density_2s": rng.gamma(3, 2, n), "polyphony": rng.integers(1, 6, n),
        "register": rng.normal(60, 10, n), "post_silence": rng.random(n) < 0.05,
        "first_in_group": rng.random(n) < 0.4, "n_in_group": rng.integers(1, 5, n),
        "entropy_dec": ent_dec, "surprise_dec": rng.integers(0, 10, n),
        "piece": piece, "group": [f"a{g}" for g in album]})


def test_fit_h5_recovers():
    df = _h5_frame(0.3, seed=1)
    df = pd.concat([df, df.assign(type="time")], ignore_index=True)  # only Pitch tokens enter the model
    f = fit_h5(df, n_wcb=999, seed=0)
    assert f["n"] == 29 * 3 * 200 and f["n_clusters"] == 29
    sd_e = df.loc[df["type"] == "pitch", "e"].std()
    assert f["ci_lo_cr1"] < 0.3 / sd_e < f["ci_hi_cr1"]
    assert f["p_wcb"] < 0.05
    assert {"g20_bits", "first_in_group", "n_in_group"} <= set(f["coefs"])
    f0 = fit_h5(_h5_frame(0.0, seed=2), n_wcb=999, seed=0)
    assert f0["p_wcb"] > 0.05
    assert f0["ci_lo_cr1"] < 0 < f0["ci_hi_cr1"]


def test_wcb_size():
    rej = 0
    for s in range(50):
        df = _h5_frame(0.0, seed=100 + s, pieces=2, rows=60, slope_sd=0.3)
        rej += fit_h5(df, n_wcb=499, seed=s)["p_wcb"] < 0.05
    assert rej / 50 <= 0.12


def test_h5_threshold():
    fit, placebo = {"coef_hcdf": 0.03, "p_wcb": 0.001}, {"p_perm": 0.01}
    d = h5_decision(fit, placebo, hcdf_valid=True, recurrence_ok=True, mode="confirmatory")
    assert d["passes"] is False and d["failing"] == ["coef < 0.05"]
    d = h5_decision({"coef_hcdf": 0.08, "p_wcb": 0.001}, placebo, True, True, "confirmatory")
    assert d["passes"] is True and d["failing"] == []
    d = h5_decision({"coef_hcdf": 0.08, "p_wcb": 0.2}, {"p_perm": 0.3}, True, True, "exploratory")
    assert d["passes"] is False and d["failing"] == ["p_wcb >= 0.05", "p_perm > 0.05"]
    assert d["mode"] == "exploratory" and "exploratory" in d["label"]


def test_hcdf_invalid_blocks():
    good_fit, good_placebo = {"coef_hcdf": 0.5, "p_wcb": 1e-4}, {"p_perm": 0.01}
    d = h5_decision(good_fit, good_placebo, hcdf_valid=False, recurrence_ok=True, mode="confirmatory")
    assert d["passes"] is False and "hcdf validation failed" in d["failing"]
    assert d["label"] == "no interpretable"
    d = h5_decision(good_fit, good_placebo, hcdf_valid=True, recurrence_ok=False, mode="confirmatory")
    assert d["passes"] is None and d["label"] == "no interpretable"


class _Notes:
    def __init__(self, arrs):
        self.arrs = arrs

    def get(self, i):
        return self.arrs[i]


def _placebo_frame(coef, seed, n_pieces=12):
    rng = np.random.default_rng(seed)
    arrs, rows = [], []
    for p in range(n_pieces):
        n = _random_notes(rng, 160)
        arrs.append(n)
        q = quantize(n)
        h = hcdf_at(piece_hcdf(_Notes(arrs), p), q["onset"].astype(np.int64))
        rows.append(pd.DataFrame({"piece": p, "group": f"a{p % 6}", "time_tick": q["onset"].astype(np.int64),
                                  "hcdf": h}))
    df = pd.concat(rows, ignore_index=True)
    n = len(df)
    z = (df["hcdf"] - df["hcdf"].mean()) / df["hcdf"].std()
    df = df.assign(type="pitch", e=coef * z + rng.normal(0, 1, n), g20_bits=rng.gamma(2, 1, n),
                   log_freq=rng.normal(0, 1, n), pos=rng.integers(1, 2049, n), density_2s=rng.gamma(3, 2, n),
                   polyphony=rng.integers(1, 6, n), register=rng.normal(60, 10, n), post_silence=rng.random(n) < .05,
                   first_in_group=rng.random(n) < 0.4, n_in_group=rng.integers(1, 5, n),
                   entropy_dec=rng.integers(0, 10, n), surprise_dec=rng.integers(0, 10, n))
    return df, _Notes(arrs)


def test_placebo_pvalue():
    df, ns = _placebo_frame(0.3, seed=0)
    pl = placebo_h5(df, ns, n=99, seed=0)
    assert len(pl["coefs"]) == 99 and pl["p_perm"] <= 0.05
    assert pl["coef_real"] == pytest.approx(fit_h5(df, n_wcb=0)["coef_hcdf"])
    df0, ns0 = _placebo_frame(0.0, seed=1)
    pl0 = placebo_h5(df0, ns0, n=99, seed=0)
    assert pl0["p_perm"] > 0.05
    assert pl0["p_perm"] == (1 + sum(c >= pl0["coef_real"] for c in pl0["coefs"])) / 100


def test_matched_gap_and_secondary():
    rng = np.random.default_rng(0)
    n = 4000
    ent = rng.integers(0, 10, n)
    fig = rng.random(n) < 0.5
    peak = rng.random(n) < 0.3 + 0.04 * ent  # peaks more frequent at high entropy (the confound to match away)
    e = 2 + 0.5 * ent + 1.0 * peak + rng.normal(0, 0.1, n)
    df = pd.DataFrame({"type": "pitch", "e": e, "c": e + 1, "entropy_dec": ent, "entropy_dec_all": ent,
                       "first_in_group": fig,
                       "hcdf_peak": peak, "post_silence": rng.random(n) < 0.1, "chord_done": np.nan,
                       "chord_degree": rng.choice(["root", "third", "fifth", "seventh", "non_chord"], n)})
    g = matched_gap(df)
    assert g["gap"] == pytest.approx(1.0, abs=0.05) and g["n_peak"] == peak.sum()
    assert df.loc[peak, "e"].mean() - df.loc[~peak, "e"].mean() > 1.2  # the raw gap is confounded
    s = secondary_h5(df)
    assert {"post_silence", "time_tokens", "chord_done", "chord_tone", "guide_tones", "convergence"} <= set(s)
    assert s["convergence"]["corr_e_c"] == pytest.approx(1.0)


def test_mixed_type_contrasts_use_pooled_deciles():
    """Time tokens have higher entropy than Pitch tokens and e depends only on entropy: matched by pooled
    deciles the time-vs-pitch gap vanishes; within-type deciles would leave most of the raw gap."""
    rng = np.random.default_rng(0)
    n = 20_000
    typ = np.where(rng.random(n) < 0.5, "time", "pitch")
    ent = np.where(typ == "time", rng.uniform(0.5, 1.5, n), rng.uniform(0.0, 1.0, n))
    df = pd.DataFrame({"type": typ, "entropy": ent, "surprise": rng.gamma(2, 1, n),
                       "e": 2 + 3 * ent + rng.normal(0, 0.1, n), "post_silence": 0.0, "chord_done": np.nan,
                       "chord_degree": None, "hcdf_peak": False, "first_in_group": 1.0})
    add_deciles(df)
    for c in ("entropy_dec", "entropy_dec_all", "surprise_dec_all"):
        assert set(df[c].unique()) == set(range(10))
    assert df.groupby("type")["entropy_dec"].mean().round(1).tolist() == [4.5, 4.5]
    s = secondary_h5(df)["time_tokens"]
    assert s["raw"] > 1.2 and abs(s["gap"]) < 0.25
    from jazzloop.exit_analysis import _stratified_diff
    within = _stratified_diff(df[df["type"].isin(["time", "pitch"])], df["type"] == "time", ["entropy_dec"])
    assert within["gap"] > 1.2  # the within-type deciles do not match across types


def test_recurrence_ok(tmp_path):
    ex = _load_script("exit_analysis")
    with pytest.raises(FileNotFoundError):
        ex.recurrence_ok(tmp_path)
    (tmp_path / "recurrence_pre.json").write_text(json.dumps({"G8": {"ignored": False}}))
    with pytest.raises(KeyError):
        ex.recurrence_ok(tmp_path)
    (tmp_path / "recurrence_pre.json").write_text(json.dumps({"Lr": {"ignored": False}}))
    assert ex.recurrence_ok(tmp_path) is True
    (tmp_path / "recurrence_check.json").write_text(json.dumps({"plan": "original", "recurrence_ignored": True}))
    assert ex.recurrence_ok(tmp_path) is False
    (tmp_path / "recurrence_check.json").write_text(json.dumps({"plan": "B", "recurrence_ignored": False}))
    assert ex.recurrence_ok(tmp_path) is True
    (tmp_path / "recurrence_pre.json").write_text(json.dumps({"Lr": {"ignored": True}}))
    assert ex.recurrence_ok(tmp_path) is False


# ---------------------------------------------------------------- scripts


def _save_ckpt(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_cfg": dataclasses.asdict(model.cfg)}, path)


def test_scripts_end_to_end(tok, tok_path, tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    data = tmp_path / "corpus"
    _corpus(data / "pijama", tok, ["train", "val", "val", "test", "test", "test"], n_notes=60, seed=3)
    small = dict(d=64, n_heads=1, d_ff=128, ctx=32)
    runs = tmp_path / "runs"
    for s in (0, 1):
        torch.manual_seed(s)
        _save_ckpt(runs / f"ft_Lr_s{s}" / "best.pt",
                   build_model(ModelConfig(arch="looped", prelude=1, core=1, coda=1, adapter_init="random", **small)))
    ex = _load_script("exit_analysis")
    common = ["--data", str(data), "--seq-len", "32", "--stride", "16", "--r-max", "6", "--tokenizer", str(tok_path)]
    assert ex.main(["--run", str(runs / "ft_Lr_s0"), "--split", "val", "--calibrate", *common]) == 0
    tau = json.loads((results / "tau.json").read_text())
    assert {"tau_star", "target_mean", "mean_depth", "by_type", "huginn"} <= set(tau)
    assert set(tau["huginn"]) == {"5e-4", "1e-3"} and tau["target_mean"] == 4.0
    # the test split stays closed before the preregistration: exit 1, nothing written
    test_args = ["--run", str(runs / "ft_Lr_s0"), "--split", "test", "--seeds", "0,1", "--n-wcb", "99",
                 "--n-placebo", "9", "--g20-tokens", str(tmp_path / "g20.parquet"), *common]
    assert ex.main(test_args) == 1
    assert not (results / "h5.json").exists()
    (results / "prereg.md").write_text("prereg\n")
    (results / "prereg.sha256").write_text(hashlib.sha256(b"prereg\n").hexdigest() + "  prereg.md\n")
    val = json.dumps({"passes": True}).encode()
    (results / "hcdf_validation.json").write_bytes(val)
    (results / "h5_mode.json").write_text(json.dumps({"mode": "confirmatory", "hcdf_validation_sha256": "0" * 64}))
    store = TokenStore(data / "pijama" / "tokens")
    rows = [(p, a, int(store.get(p)[a])) for p in store.ids("test") for a in range(1, len(store.get(p)))]
    pd.DataFrame(rows, columns=["piece_id", "abs_index", "target"]).assign(bits=1.0).to_parquet(
        tmp_path / "g20.parquet")
    # no recurrence flags -> refuses; Lr entry missing -> refuses; stale validation sha256 -> refuses
    (results / "h5_mode.json").write_text(json.dumps({"mode": "confirmatory",
                                                      "hcdf_validation_sha256": hashlib.sha256(val).hexdigest()}))
    assert ex.main(test_args) == 1
    (results / "recurrence_pre.json").write_text(json.dumps({"L4": {"ignored": False}}))
    assert ex.main(test_args) == 1
    (results / "recurrence_pre.json").write_text(json.dumps({"Lr": {"ignored": False}}))
    (results / "hcdf_validation.json").write_text(json.dumps({"passes": False}))
    assert ex.main(test_args) == 1
    (results / "hcdf_validation.json").write_bytes(val)
    assert not (results / "h5.json").exists()
    assert ex.main([*test_args[:5], "1", *test_args[6:]]) == 2  # seed 0 decides: it must be among the seeds
    assert ex.main(test_args) == 0
    h5 = json.loads((results / "h5.json").read_text())
    assert h5["seed"] == 0 and h5["analysis_choices"] == H5_ANALYSIS_CHOICES
    assert h5["coverage"] == 1.0 and h5["fit"]["n"] == h5["fit"]["n_pitch_rows"]
    assert h5["decision"]["mode"] == "confirmatory" and set(h5["robustness"]) == {"1"}
    assert {"fit", "placebo", "matched_gap", "secondary", "decision"} <= set(h5)
    by_type = pd.read_csv(results / "exit_by_type.csv")
    assert set(by_type["seed"]) == {0, 1} and "pitch" in set(by_type["type"])
    ad = _load_script("adaptive_decode")
    assert ad.main(["--run", str(runs / "ft_Lr_s0"), "--data", str(data), "--n-windows", "2", "--win-len", "16",
                    "--r-max", "6", "--tokenizer", str(tok_path)]) == 0
    a = json.loads((results / "adaptive.json").read_text())
    assert a["n_windows"] == 2 and a["tau"] == tau["tau_star"]
    assert {"corr_pearson", "bpn_adaptive", "mean_depth_adaptive", "bpn_fixed_same_mean", "seconds_adaptive"} <= set(a)
