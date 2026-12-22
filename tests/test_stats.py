import hashlib
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jazzloop import guard
from jazzloop.exit_analysis import H5_ANALYSIS_CHOICES, h5_decision
from jazzloop.runs import resolve_run
from jazzloop.stats import (RHO_TEXT, decide, did_bootstrap, did_signs, group_bootstrap, h4_check, interpretation_flags,
                            memorization_gap, paired_delta, pre_noise_flag, rho_bootstrap, rho_vs_text, robust, rstar,
                            seed_average)

ROOT = Path(__file__).resolve().parents[1]
NB = 2000  # bootstrap replicates in tests


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pieces(n=290, n_groups=29, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_groups), n // n_groups).astype(str)
    notes = rng.integers(100, 600, len(groups)).astype(float)
    return rng, groups, notes


# ---------------------------------------------------------------- bootstrap


def test_bootstrap_covers_true_delta():
    rng, groups, notes = _pieces()
    bits_b = notes * (3.0 + rng.normal(0, 0.3, len(notes)))
    bits_a = bits_b + notes * (0.1 + rng.normal(0, 0.05, len(notes)))
    d = paired_delta(bits_a, bits_b, notes, groups, n_boot=NB, seed=0)
    assert d["lo"] < 0.1 < d["hi"]
    assert d["est"] == pytest.approx(bits_a.sum() / notes.sum() - bits_b.sum() / notes.sum())
    assert d["se"] > 0 and d["n_groups"] == 29


def test_album_bootstrap_wider():
    rng, groups, notes = _pieces()
    album = rng.normal(0, 0.15, 29)[groups.astype(int)]  # shared album effect on the delta
    bits_b = notes * 3.0
    bits_a = bits_b + notes * (0.1 + album + rng.normal(0, 0.02, len(notes)))
    g = paired_delta(bits_a, bits_b, notes, groups, n_boot=NB, seed=0)
    p = paired_delta(bits_a, bits_b, notes, None, n_boot=NB, seed=0)
    assert g["est"] == pytest.approx(p["est"])
    assert (g["hi"] - g["lo"]) > 2 * (p["hi"] - p["lo"])
    assert p["n_groups"] == len(notes)


def test_group_bootstrap_vectorized_stat():
    # stat_fn sees column sums; the same seed gives the same resamples
    rng, groups, notes = _pieces()
    frames = {"x": pd.DataFrame({"bits": notes * 2.0, "n": notes})}
    out = group_bootstrap(lambda s: s["x"]["bits"] / s["x"]["n"], frames, groups, n_boot=200, seed=3)
    assert out["est"] == pytest.approx(2.0) and out["lo"] == pytest.approx(2.0) and out["hi"] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        group_bootstrap(lambda s: s["x"]["bits"], {"x": frames["x"], "y": frames["x"].iloc[:10]}, groups, n_boot=10)


def test_rho_nan_when_gap_small():
    rng, groups, notes = _pieces()
    base = 3.0 + rng.normal(0, 0.3, len(notes))
    g8 = notes * base
    g20 = notes * (base + rng.normal(0, 0.2, len(notes)))  # no systematic gap
    l4 = notes * (base - 0.05)
    out = rho_bootstrap(g8, g20, l4, notes, groups, n_boot=NB, seed=0)
    assert out["gap_over_se"] <= 2
    assert np.isnan(out["rho"]) and np.isnan(out["lo"]) and out["vs_text"] == "indefinido"


def test_rho_vs_text():
    assert RHO_TEXT == (0.36, 0.53)
    assert rho_vs_text(0.60, 0.80) == "mayor que en texto"
    assert rho_vs_text(0.40, 0.50) == "como en texto"
    assert rho_vs_text(0.10, 0.30) == "menor que en texto"
    assert rho_vs_text(0.30, 0.40) == "como en texto"  # overlaps the band
    assert rho_vs_text(float("nan"), float("nan")) == "indefinido"
    rng, groups, notes = _pieces()
    base = 3.0 + rng.normal(0, 0.3, len(notes))
    g8, g20 = notes * base, notes * (base - 0.5)
    l4 = notes * (base - 0.35 + rng.normal(0, 0.01, len(notes)))  # rho ~ 0.7
    out = rho_bootstrap(g8, g20, l4, notes, groups, n_boot=NB, seed=0)
    assert out["rho"] == pytest.approx(0.7, abs=0.01) and out["lo"] > 0.53
    assert out["vs_text"] == "mayor que en texto" and out["gap_over_se"] > 2


def test_did():
    rng, groups, notes = _pieces()
    base = 3.0 + rng.normal(0, 0.3, len(notes))
    g20_scr = notes * (base + 0.5)
    l4_scr = g20_scr + notes * (-0.2 + rng.normal(0, 0.05, len(notes)))
    g20_ft = notes * base
    l4_ft = g20_ft + notes * (0.1 + rng.normal(0, 0.05, len(notes)))
    out = did_bootstrap(l4_scr, g20_scr, l4_ft, g20_ft, notes, groups, n_boot=NB, seed=0)
    assert out["est"] == pytest.approx(-0.3, abs=0.02)
    assert out["hi"] < 0
    assert out["delta_scr"] == pytest.approx(-0.2, abs=0.02) and out["delta_ft"] == pytest.approx(0.1, abs=0.02)


def test_did_signs_nine():
    scr, ft = [-0.1, -0.1, 0.05], [0.0, 0.1, 0.1]
    assert all(s - f < 0 for s, f in zip(scr, ft))  # the 3 same-index pairs are negative
    assert did_signs(scr, ft) is False                # but 0.05 - 0.0 > 0
    assert did_signs([-0.3, -0.2, -0.25], [0.0, 0.1, -0.1]) is True


# ---------------------------------------------------------------- H4 and r*


def _h4_bits(curve: dict, seed=0):
    rng, groups, notes = _pieces(seed=seed)
    piece = rng.normal(0, 0.3, len(notes))  # shared across r
    return {r: notes * (b + piece + rng.normal(0, 0.002, len(notes))) for r, b in curve.items()}, notes, groups


FLAT = {1: 3.0, 2: 2.7, 3: 2.55, 4: 2.5, 5: 2.5, 6: 2.5, 8: 2.5, 12: 2.5, 16: 2.6, 24: 2.8}


def test_h4_check():
    bits, notes, groups = _h4_bits(FLAT)
    out = h4_check(bits, notes, groups, rstar=4, n_boot=NB, seed=0)
    assert out["passes"] is True and out["r_min"] in (4, 5, 6, 8, 12)
    assert out["delta_4_1"]["hi"] < 0
    assert set(out["table"]) == set(FLAT)  # 16 and 24 are reported (descriptive)
    worse8 = {**FLAT, 8: 2.5 * 1.01}
    bits, notes, groups = _h4_bits(worse8)
    out = h4_check(bits, notes, groups, rstar=4, n_boot=NB, seed=0)
    assert out["passes"] is False and out["table"][8]["rel_hi"] > 0.005
    low16 = {**FLAT, 16: 2.3}
    bits, notes, groups = _h4_bits(low16)
    out = h4_check(bits, notes, groups, rstar=4, n_boot=NB, seed=0)
    assert out["r_min"] != 16 and out["r_min"] <= 12 and out["passes"] is True
    # r* outside the fixed set joins the candidates
    with_r7 = {**FLAT, 7: 2.4}
    bits, notes, groups = _h4_bits(with_r7)
    assert h4_check(bits, notes, groups, rstar=7, n_boot=200, seed=0)["r_min"] == 7
    assert h4_check(bits, notes, groups, rstar=4, n_boot=200, seed=0)["r_min"] != 7
    # no flat-curve claim if r=4 does not beat r=1
    no_gain = {**FLAT, 4: 3.0}
    bits, notes, groups = _h4_bits(no_gain)
    assert h4_check(bits, notes, groups, rstar=6, n_boot=200, seed=0)["passes"] is False


def test_h4_not_interpretable():
    bits, notes, groups = _h4_bits(FLAT)
    out = h4_check(bits, notes, groups, rstar=4, recurrence_ok=False, n_boot=200, seed=0)
    assert out["passes"] is None and out["label"] == "no interpretable"


def test_rstar():
    # Brief example {1: 3.0, 4: 2.50, 6: 2.495, 8: 2.49, 12: 2.492} expects 6, but 2.495 > 1.002 * 2.49 = 2.49498:
    # under the preregistered rule (within 0.2 % of the minimum, PLAN §8.1) it gives 8. With 2.494 it gives 6.
    assert rstar({1: 3.0, 4: 2.50, 6: 2.494, 8: 2.49, 12: 2.492}, tol=0.002) == 6
    assert rstar({1: 3.0, 4: 2.50, 6: 2.495, 8: 2.49, 12: 2.492}, tol=0.002) == 8
    assert rstar({1: 3.0, 4: 2.50, 6: 2.494, 8: 2.49, 12: 2.492, 16: 2.0, 24: 1.9}, tol=0.002) == 6  # r > 12 ignored
    assert rstar({1: 3.0, 4: 2.50}, tol=0.002) == 4


# ---------------------------------------------------------------- decisions


def test_decide():
    boot = {"est": -0.1, "lo": -0.2, "hi": -0.05}
    assert decide(boot, None) == "A<B"
    assert decide(boot, [-0.1, -0.12, -0.08]) == "A<B"
    assert decide(boot, [-0.1, -0.12, 0.01]) == "no distinguible"  # CI excludes 0 but one seed flips
    assert decide({"est": 0.1, "lo": 0.05, "hi": 0.2}, [0.1, 0.1, 0.2]) == "A>B"
    assert decide({"est": -0.1, "lo": -0.2, "hi": 0.01}, [-0.1, -0.1, -0.1]) == "no distinguible"
    assert decide({"est": float("nan"), "lo": float("nan"), "hi": float("nan")}, None) == "no distinguible"


def test_robust():
    assert robust("A<B", "A>B", "al solapamiento de composiciones") == "no robusta al solapamiento de composiciones"
    assert robust("A<B", "A>B", "a duplicados u obras compartidas") == "no robusta a duplicados u obras compartidas"
    assert robust("A<B", "A<B", "al solapamiento de composiciones") == "A<B"
    assert robust("A>B", "no distinguible", "a duplicados u obras compartidas") == \
        "no robusta a duplicados u obras compartidas"
    assert robust("no distinguible", "A>B", "al solapamiento de composiciones") == "no distinguible"


def test_pre_noise_flag():
    assert pre_noise_flag(0.06, -0.1) is True
    assert pre_noise_flag(-0.04, 0.1) is False


def test_interpretation_flags():
    check = {"plan": "original", "passes": True, "recurrence_ignored": False, "core_norm": "pre",
             "adapter_init": "identity_e", "arms": {}}
    pre = {"L4": {"bpn_r1": 3.2, "bpn_r4": 3.0, "rel_gap": 0.0667, "ignored": False},
           "Lr": {"bpn_r1": 3.01, "bpn_r4": 3.0, "rel_gap": 0.0033, "ignored": True}}
    f = interpretation_flags(check, pre)
    assert f["L4"]["recurrence_ok"] is True and f["L4"]["h1_h2_caveat"] is None
    assert f["Lr"]["recurrence_ok"] is False and f["Lr"]["h1_h2_caveat"] == "el looped no usó la recurrencia"
    assert f["Lr"]["h4_h5"] == "no interpretable" and f["L4"]["h4_h5"] is None
    bits, notes, groups = _h4_bits(FLAT)
    assert h4_check(bits, notes, groups, rstar=4, recurrence_ok=f["Lr"]["recurrence_ok"],
                    n_boot=100)["label"] == "no interpretable"
    good_fit, good_placebo = {"coef_hcdf": 0.2, "p_wcb": 0.001}, {"p_perm": 0.01}
    assert h5_decision(good_fit, good_placebo, True, f["Lr"]["recurrence_ok"], "confirmatory")["label"] == \
        "no interpretable"
    assert h5_decision(good_fit, good_placebo, True, f["L4"]["recurrence_ok"], "confirmatory")["passes"] is True
    # recurrence ignored at the end of the sweep (plan B also failed): caveat on both looped arms
    ign = {**check, "plan": "none", "recurrence_ignored": True}
    pre_ok = {a: {**v, "ignored": False} for a, v in pre.items()}
    f = interpretation_flags(ign, pre_ok)
    for arm in ("L4", "Lr"):
        assert f[arm]["recurrence_ok"] is False
        assert f[arm]["h1_h2_caveat"] == "el looped no usó la recurrencia"
        assert f[arm]["h4_h5"] == "no interpretable"
    assert interpretation_flags(check, pre_ok)["Lr"]["recurrence_ok"] is True
    assert interpretation_flags(None, pre_ok)["Lr"]["recurrence_ok"] is True
    with pytest.raises(KeyError):
        interpretation_flags(check, {"Lr": {"bpn_r1": 3.0}})


def test_seed_average_and_memorization():
    rng, groups, notes = _pieces(n=60, n_groups=6)
    n = len(notes)

    def frame(scale, order):
        df = pd.DataFrame({"piece_id": np.arange(n), "group": groups, "n_notes": notes.astype(int),
                           "n_tokens": (notes * 4).astype(int), "seconds": notes / 5,
                           **{c: notes * scale for c in ("bits_total", "bits_time", "bits_pitch", "bits_vel",
                                                          "bits_dur", "bits_special")}})
        return df.iloc[order].reset_index(drop=True)

    avg = seed_average([frame(2.0, np.arange(n)), frame(4.0, rng.permutation(n))])
    assert list(avg["piece_id"]) == list(range(n))
    assert np.allclose(avg["bits_total"], notes * 3.0) and list(avg["group"]) == list(groups)
    with pytest.raises(ValueError):
        seed_average([frame(2.0, np.arange(n)), frame(2.0, np.arange(n)).iloc[1:]])
    has = pd.Series(np.arange(n) % 2 == 0)
    bits = notes * np.where(has, 2.5, 3.0)
    m = memorization_gap(bits, notes, has, groups, n_boot=200, seed=0)
    assert m["est"] == pytest.approx(-0.5) and m["n_with"] == n // 2 and m["n_without"] == n // 2


def test_resolve_run(tmp_path):
    runs = tmp_path / "runs"
    (runs / "pre_G20").mkdir(parents=True)
    assert resolve_run("pre_G20", runs) == runs / "pre_G20"
    (runs / "pre_G20" / "SPIKE").write_text("x")
    (runs / "pre_G20_lr2").mkdir()
    assert resolve_run("pre_G20", runs) == runs / "pre_G20"  # the restart has not finished
    (runs / "pre_G20_lr2" / "DONE").write_text("")
    assert resolve_run("pre_G20", runs) == runs / "pre_G20_lr2"
    (runs / "pre_G8").mkdir()
    (runs / "pre_G8" / "DONE").write_text("")
    (runs / "pre_G8_lr2").mkdir()
    (runs / "pre_G8_lr2" / "DONE").write_text("")
    assert resolve_run("pre_G8", runs) == runs / "pre_G8"  # the original did not diverge


# ---------------------------------------------------------------- preregistration

ARMS = ("G8", "L4", "G20", "Lr")


def _git(repo, *args, env=None):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                          cwd=repo, check=True, capture_output=True, text=True, env=env)


def _test_run_names():
    names = [f"pre_{a}" for a in ARMS] + ["pre_G8s1"]
    names += [f"ft_{a}_s{s}" for a in ARMS for s in (0, 1, 2)] + ["ft_G8s1"]
    names += [f"scr_{a}_s0" for a in ARMS] + [f"scr_{a}_s{s}" for a in ("G20", "L4") for s in (1, 2)]
    names += [f"scr32_{a}_s{s}" for a in ("G20", "L4") for s in (0, 1, 2)]
    return names


def _make_run(runs, name, git_sha):
    """A finished run whose config.yaml records env.git (HEAD at run start), as train_loop writes it."""
    d = runs / name
    d.mkdir(parents=True)
    _set_env_git(d / "config.yaml", name, git_sha)
    (d / ("final.pt" if name.startswith("pre_") else "best.pt")).write_bytes(name.encode())
    (d / "DONE").write_text("")


def _set_env_git(cfg, name, git_sha):
    env = {} if git_sha is None else {"git": git_sha}
    cfg.write_text(json.dumps({"name": name, "env": env}))  # JSON is valid YAML


def _h5_commit(repo):
    return _git(repo, "log", "--format=%H", "--", "results/h5_mode.json").stdout.split()[0]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A temp git repo shaped like the project, with every input of prereg committed."""
    root = tmp_path / "proj"
    results = root / "results"
    for d in ("results", "configs", "src", "scripts", "queues"):
        (root / d).mkdir(parents=True)
    (root / ".gitignore").write_text("runs/\nqueues/*.log\n")
    (root / "src" / "x.py").write_text("x = 1\n")
    hv = json.dumps({"passes": True, "contrast": 0.07, "lo": 0.05, "hi": 0.1}).encode()
    (results / "hcdf_validation.json").write_bytes(hv)
    (results / "h5_mode.json").write_text(json.dumps({"mode": "confirmatory", "date": "2026-12-12",
                                                      "hcdf_validation_sha256": hashlib.sha256(hv).hexdigest()}))
    _git(root, "init", "-q")
    _git(root, "add", "src")
    _git(root, "commit", "-q", "-m", "init")
    init = _git(root, "rev-parse", "HEAD").stdout.strip()
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "h5 mode")
    h5_commit = _git(root, "rev-parse", "HEAD").stdout.strip()
    runs = root / "runs"
    (runs / "smoke_gpt512").mkdir(parents=True)
    _set_env_git(runs / "smoke_gpt512" / "config.yaml", "smoke", init)  # smoke runs may predate the H5 mode
    for name in _test_run_names():
        _make_run(runs, name, h5_commit)
    choice = {a: {"run": f"ft_{a}_lr0.1_do0", "lr": 1e-4, "dropout": 0.0, "branch_epoch": 2, "val_bpn": 3.0,
                  "tokens_seen": 1000} for a in ARMS}
    files = {
        "lr_choice.json": {"G8": 4e-4, "G20": 2e-4, "L4": 2e-4, "Lr": 2e-4, "plan": "original"},
        "recurrence_check.json": {"plan": "original", "passes": True, "recurrence_ignored": False, "core_norm": "pre",
                                  "adapter_init": "identity_e", "arms": {}},
        "recurrence_pre.json": {"L4": {"bpn_r1": 3.2, "bpn_r4": 3.0, "rel_gap": 0.067, "ignored": False},
                                "Lr": {"bpn_r1": 3.2, "bpn_r4": 3.0, "rel_gap": 0.067, "ignored": False}},
        "ft_choice.json": choice,
        "scr_choice.json": {a: {**v, "run": f"scr_{a}_lr1_do0.1"} for a, v in choice.items()},
        "tau.json": {"tau_star": 0.01, "target_mean": 4.0, "mean_depth": 4.0, "by_type": {}, "huginn": {}},
        "rstar.json": {"rstar": 6, "bpn_by_r": {"1": 3.0, "6": 2.5}, "tol": 0.002, "r_cap": 12},
    }
    for k, v in files.items():
        (results / k).write_text(json.dumps(v))
    (root / "configs" / "pre_G8.yaml").write_text("name: pre_G8\n")
    for a in ARMS:
        for run in (f"ft_{a}_lr0.1_do0", f"scr_{a}_lr1_do0.1"):
            (root / "configs" / f"{run}.yaml").write_text(f"name: {run}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "results: frozen choices before prereg")
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    return root


def test_prereg_writes_and_unlocks(repo):
    pr = _load_script("prereg")
    results = repo / "results"
    assert pr.main([]) == 0
    md = (results / "prereg.md").read_bytes()
    sha = (results / "prereg.sha256").read_text()
    assert sha == hashlib.sha256(md).hexdigest() + "  prereg.md\n"
    guard.check_test_access("test")  # unlocked
    text = md.decode()
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    assert head in text
    assert "confirmatory" in text and "1,028" in text and "+0,076" in text
    assert json.dumps(H5_ANALYSIS_CHOICES, indent=2, ensure_ascii=False) in text
    assert "0,36" in text and "residual" in text
    runs_txt = (results / "test_runs.txt").read_text().split("\n")
    listed = [ln.split()[0] for ln in runs_txt if ln and not ln.startswith("#")]
    assert len(listed) == 5 + 13 + 8 + 6
    assert "runs/pre_G8s1" in listed and "runs/ft_G8s1" in listed and "runs/scr_L4_s2" in listed and "runs/scr32_G20_s0" in listed
    assert hashlib.sha256(b"pre_G8").hexdigest() in text  # checkpoint hash
    assert pr.main([]) == 1  # once only: prereg.md exists


def test_prereg_resolves_restarts_and_plan_b(repo):
    runs = repo / "runs"
    (runs / "ft_L4_s1" / "DONE").unlink()
    (runs / "ft_L4_s1" / "DIVERGED").write_text("nan")
    _make_run(runs, "ft_L4_s1_lr2", _git(repo, "rev-parse", "HEAD").stdout.strip())
    rc = json.loads((repo / "results" / "recurrence_check.json").read_text())
    (repo / "results" / "recurrence_check.json").write_text(json.dumps({**rc, "plan": "B", "core_norm": "sandwich",
                                                                         "adapter_init": "random"}))
    _git(repo, "commit", "-q", "-am", "plan B")
    pr = _load_script("prereg")
    assert pr.main([]) == 0
    listed = (repo / "results" / "test_runs.txt").read_text()
    assert "runs/ft_L4_s1_lr2" in listed and "runs/ft_L4_s1 " not in listed
    assert "diferencia de normalización del núcleo" in (repo / "results" / "prereg.md").read_text()


def test_prereg_refuses_dirty_tree(repo):
    pr = _load_script("prereg")
    results = repo / "results"
    (results / "extra.json").write_text("{}")  # untracked file in results/
    assert pr.main([]) == 1 and not (results / "prereg.md").exists()
    _git(repo, "add", "results/extra.json")      # staged but not committed
    assert pr.main([]) == 1
    _git(repo, "commit", "-q", "-m", "extra")
    (repo / "configs" / "pre_G8.yaml").write_text("name: changed\n")  # modified tracked config
    assert pr.main([]) == 1
    _git(repo, "checkout", "configs/pre_G8.yaml")
    (repo / "queues" / "x.log").write_text("log\n")  # only an untracked queue log (and runs/): allowed
    (repo / "queues" / "pre.txt").write_text("pre_G8\n")  # outside results configs src scripts
    assert pr.main([]) == 0


def test_prereg_requires_inputs(repo):
    pr = _load_script("prereg")
    _git(repo, "rm", "-q", "results/rstar.json")
    _git(repo, "commit", "-q", "-m", "drop rstar")
    assert pr.main([]) == 1
    _git(repo, "revert", "--no-edit", "HEAD")
    assert pr.main([]) == 0
    for f in ("prereg.md", "prereg.sha256", "test_runs.txt"):
        (repo / "results" / f).unlink()
    (repo / "runs" / "scr_G20_s2" / "DONE").unlink()  # a listed run that never finished
    assert pr.main([]) == 1
    (repo / "runs" / "scr_G20_s2" / "DONE").write_text("")
    # P25 schema: an arm missing from ft_choice, a missing key, or a missing chosen config -> refuses
    fc_path = repo / "results" / "ft_choice.json"
    fc = json.loads(fc_path.read_text())
    for bad in ({a: v for a, v in fc.items() if a != "Lr"},
                {**fc, "G8": {k: v for k, v in fc["G8"].items() if k != "tokens_seen"}},
                {**fc, "Lr": "ft_Lr_lr0.1_do0"}, "{not json"):  # malformed: refuses, no traceback
        fc_path.write_text(bad if isinstance(bad, str) else json.dumps(bad))
        _git(repo, "commit", "-q", "-am", "bad ft_choice")
        assert pr.main([]) == 1
        _git(repo, "reset", "-q", "--hard", "HEAD~1")
    _git(repo, "rm", "-q", "configs/scr_Lr_lr1_do0.1.yaml")
    _git(repo, "commit", "-q", "-m", "drop chosen config")
    assert pr.main([]) == 1 and not (repo / "results" / "prereg.md").exists()


def test_prereg_h5_mode_rules(repo, tmp_path):
    pr = _load_script("prereg")
    results = repo / "results"
    # changed in a 2nd commit -> refuses
    h5 = json.loads((results / "h5_mode.json").read_text())
    (results / "h5_mode.json").write_text(json.dumps({**h5, "mode": "exploratory"}))
    _git(repo, "commit", "-q", "-am", "change h5 mode")
    assert pr.main([]) == 1
    _git(repo, "revert", "--no-edit", "HEAD")  # a revert is a 3rd commit: still refused
    assert pr.main([]) == 1
    # ordering by ancestry: a non-smoke run started before the h5_mode commit -> refuses
    _git(repo, "reset", "-q", "--hard", "HEAD~2")
    cfg = repo / "runs" / "pre_L4" / "config.yaml"
    init = _git(repo, "rev-list", "--max-parents=0", "HEAD").stdout.strip()
    _set_env_git(cfg, "pre_L4", init)
    assert pr.main([]) == 1
    _set_env_git(cfg, "pre_L4", None)  # no env.git -> refuses
    assert pr.main([]) == 1
    for text in ("name: pre_L4\nenv: null\n", "- not\n- a mapping\n", "env: [1, 2]\n", "env: {git: 7}\n",
                 "{unclosed: ["):  # malformed config.yaml -> refuses, no traceback
        cfg.write_text(text)
        assert pr.main([]) == 1
    _set_env_git(cfg, "pre_L4", "0123456789abcdef0123456789abcdef01234567")  # unknown to the repo -> refuses
    assert pr.main([]) == 1
    os.utime(cfg, (1e9, 1e9))  # file times no longer matter
    _set_env_git(cfg, "pre_L4", _git(repo, "rev-parse", "HEAD").stdout.strip())  # started after it -> passes
    os.utime(cfg, (1e9, 1e9))
    assert pr.main([]) == 0
    for f in ("prereg.md", "prereg.sha256", "test_runs.txt"):
        (results / f).unlink()
    _set_env_git(cfg, "pre_L4", _h5_commit(repo))  # started at the h5_mode commit itself -> passes
    assert pr.main([]) == 0
    for f in ("prereg.md", "prereg.sha256", "test_runs.txt"):
        (results / f).unlink()
    # missing -> refuses
    _git(repo, "rm", "-q", "results/h5_mode.json")
    _git(repo, "commit", "-q", "-m", "rm h5")
    assert pr.main([]) == 1
    # stale hcdf_validation sha256 -> refuses
    _git(repo, "reset", "-q", "--hard", "HEAD~1")
    (results / "hcdf_validation.json").write_text(json.dumps({"passes": False}))
    _git(repo, "commit", "-q", "-am", "new validation")
    assert pr.main([]) == 1


# ---------------------------------------------------------------- aggregation


def _val_csv(run, rows):
    run.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["step", "tokens", "phase", "set", "r", "stride", "bpn"]).to_csv(run / "val.csv",
                                                                                                index=False)
    (run / "DONE").write_text("")


def test_aggregate_pre_and_val(tmp_path, monkeypatch):
    results = tmp_path / "results"
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    runs = tmp_path / "runs"
    bpn = {"G8": 3.0, "L4": 2.9, "G20": 2.8, "Lr": 2.85, "G8s1": 3.01}
    for arm, b in bpn.items():
        looped = arm in ("L4", "Lr")
        rows = []
        for phase, off in (("slow", 0.2), ("final", 0.0)):
            r_main = 4 if looped else None
            rows += [(100, 1000, phase, "aria_val", r_main, 2048, b + off),
                     (100, 1000, phase, "pijama_val", r_main, 2048, b + 0.5 + off)]
            if looped:
                b1 = b * (1.005 if arm == "Lr" else 1.1)
                rows += [(100, 1000, phase, "aria_val", 1, 2048, b1 + off), (100, 1000, phase, "aria_val", 8, 2048, b)]
        _val_csv(runs / f"pre_{arm}", rows)
        if looped:
            pd.DataFrame([(100, "stable", 4, 10.0, 0.3, 0.05)],
                         columns=["step", "phase", "r", "state_norm", "token_cos", "wh_we_ratio"]).to_csv(
                runs / f"pre_{arm}" / "monitors.csv", index=False)
    (runs / "pre_G20" / "DONE").unlink()
    (runs / "pre_G20" / "DIVERGED").write_text("nan")
    _val_csv(runs / "pre_G20_lr2", [(1, 1, "final", "aria_val", None, 2048, 2.7),
                                    (1, 1, "final", "pijama_val", None, 2048, 3.2)])
    ag = _load_script("aggregate")
    assert ag.main(["--phase", "pre"]) == 0
    rp = json.loads((results / "recurrence_pre.json").read_text())
    assert set(rp) == {"L4", "Lr"} and set(rp["Lr"]) == {"bpn_r1", "bpn_r4", "rel_gap", "ignored"}
    assert rp["Lr"]["ignored"] is True and rp["L4"]["ignored"] is False
    assert rp["L4"]["bpn_r4"] == pytest.approx(2.9) and rp["L4"]["rel_gap"] == pytest.approx(0.1)
    summ = (results / "pre_summary.md").read_text()
    assert "pre_G20_lr2" in summ and "G20 < G8" in summ and "2.7000" in summ
    # val: r* from runs/ft_Lr_s0/eval/val_r*.json
    ev = runs / "ft_Lr_s0" / "eval"
    ev.mkdir(parents=True)
    for r, b in {1: 3.0, 4: 2.50, 6: 2.494, 8: 2.49, 12: 2.492, 16: 2.0}.items():
        (ev / f"val_r{r}.json").write_text(json.dumps({"bpn": b, "r": r}))
    assert ag.main(["--phase", "val"]) == 0
    rs = json.loads((results / "rstar.json").read_text())
    assert rs["rstar"] == 6 and rs["tol"] == 0.002 and rs["r_cap"] == 12 and rs["bpn_by_r"]["16"] == 2.0


def _eval_frame(rng, pids, groups, notes, bpn, noise=0.05):
    b = notes * (bpn + rng.normal(0, noise, len(pids)))
    return pd.DataFrame({"piece_id": pids, "group": groups, "bits_total": b, "bits_time": b * 0.3,
                         "bits_pitch": b * 0.4, "bits_vel": b * 0.2, "bits_dur": b * 0.1, "bits_special": 0.0,
                         "n_tokens": (notes * 4).astype(int), "n_notes": notes.astype(int), "seconds": notes / 5})


REC_PRE_OK = {"L4": {"bpn_r1": 3.0, "bpn_r4": 2.9, "rel_gap": 0.03, "ignored": False},
              "Lr": {"bpn_r1": 3.0, "bpn_r4": 2.9, "rel_gap": 0.03, "ignored": False}}


def _final_setup(tmp_path, monkeypatch, *, g8s1_ft=3.15, rec_pre=REC_PRE_OK, scr_l4_title_shift=False, skip=(),
                 skip_evals=(), prereg=True, scr32_level=None):
    """Synthetic per-piece test evaluations for aggregate --phase final. ``g8s1_ft``: FT bpn of the G8-s1 lineage
    (3.15 puts the PRE-noise gap at ~0.15, above half of every FT |Δ|); ``scr_l4_title_shift``: SCR L4 gets
    −0.9 bpn on titles seen in train and +0.25 on the rest, so its SCR claims flip sign on the title-disjoint
    subset; ``skip``: run names not created; ``skip_evals``: (run, r) test evaluations not written."""
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    runs, data = tmp_path / "runs", tmp_path / "data"
    rng = np.random.default_rng(0)
    # PiJAMA: 40 test pieces in 8 albums (store rows 10..49); Aria: 30 aria_test segments; JTD: 20 pieces
    n_pj = 50
    pj = pd.DataFrame({"split": ["train"] * 10 + ["test"] * 40, "group": [f"a{i // 5}" for i in range(n_pj)],
                       "has_title_in_train": [i % 3 == 0 for i in range(n_pj)]})
    (data / "pijama" / "tokens").mkdir(parents=True)
    pj.to_parquet(data / "pijama" / "tokens" / "pieces.parquet")
    ar = pd.DataFrame({"split": ["aria_test"] * 30, "file_id": [f"f{i // 2}" for i in range(30)],
                       "heldout_score": [0.01 if i % 4 else 0.2 for i in range(30)]})
    (data / "aria").mkdir(parents=True)
    ar.to_parquet(data / "aria" / "pieces.parquet")
    test_ids = np.arange(10, 50)
    test_groups = pj["group"].to_numpy()[test_ids]
    notes = rng.integers(100, 400, len(test_ids)).astype(float)
    aria_ids = np.arange(30)
    aria_notes = rng.integers(100, 400, 30).astype(float)
    jtd_ids, jtd_notes = np.arange(20), rng.integers(100, 400, 20).astype(float)
    level = {"G8": 3.0, "L4": 2.9, "G20": 2.8, "Lr": 2.88}
    scr_level = {"G8": 3.5, "L4": 3.3, "G20": 3.45, "Lr": 3.32}
    scr32_level = scr32_level or {"L4": 3.2, "G20": 3.35}

    def put(run, split, df, r=None):
        if run in skip or (split == "test" and (run, r) in skip_evals):
            return
        ev = runs / run / "eval"
        ev.mkdir(parents=True, exist_ok=True)
        stem = split if r is None else f"{split}_r{r}"
        df.to_parquet(ev / f"{stem}.parquet")
        (runs / run / "DONE").write_text("")

    has_test = pj["has_title_in_train"].to_numpy()[test_ids]

    def put_all(run, arm, b):
        looped = arm in ("L4", "Lr")
        noise = 0.0 if run.startswith("ft_Lr") else 0.05  # flat Lr curve for r in [2, 12]: H4 passes
        tb = b + np.where(has_test, -0.9, 0.25) if scr_l4_title_shift and run.startswith("scr_L4") else b
        rs = [4] if looped else [None]
        if run.startswith("ft_Lr"):
            rs = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24]
        if run == "ft_L4_s0":
            rs = [2, 3, 4, 5, 6, 8]
        for r in rs:
            rb = b if r in (None, 4) else b + (0.5 if r == 1 else 0.0 if r < 16 else 0.1)
            trb = tb + (rb - b)
            put(run, "test", _eval_frame(rng, test_ids, test_groups, notes, trb, noise), r)
            put(run, "jtd_eval", _eval_frame(rng, jtd_ids, (jtd_ids % 5).astype(str), jtd_notes, rb + 1), r)

    for arm, b in level.items():
        put(f"pre_{arm}", "aria_test", _eval_frame(rng, aria_ids, ar["file_id"].to_numpy(), aria_notes, b + 0.3),
            4 if arm in ("L4", "Lr") else None)
        for s in (0, 1, 2):
            put_all(f"ft_{arm}_s{s}", arm, b)
        put_all(f"scr_{arm}_s0", arm, scr_level[arm])
    put("pre_G8s1", "aria_test", _eval_frame(rng, aria_ids, ar["file_id"].to_numpy(), aria_notes, 3.31))
    put_all("ft_G8s1", "G8", g8s1_ft)
    for arm in ("G20", "L4"):
        for s in (1, 2):
            put_all(f"scr_{arm}_s{s}", arm, scr_level[arm])
        for s in (0, 1, 2):
            put_all(f"scr32_{arm}_s{s}", arm, scr32_level[arm])
    for k, v in {"rstar.json": {"rstar": 6},
                 "recurrence_check.json": {"plan": "original", "passes": True, "recurrence_ignored": False,
                                           "core_norm": "pre", "adapter_init": "identity_e", "arms": {}},
                 "recurrence_pre.json": rec_pre,
                 "h5.json": {"seed": 0, "fit": {"coef_hcdf": 0.08, "ci_lo_cr1": 0.06, "ci_hi_cr1": 0.1, "p_wcb": 0.01,
                                                "coefs": {"g20_bits": 0.3}, "se_coefs": {"g20_bits": 0.02},
                                                "n_clusters": 8},
                             "placebo": {"p_perm": 0.01}, "decision": {"passes": True, "label": "confirmatory: passes"},
                             "robustness": {"1": {"coef_hcdf": 0.07, "p_wcb": 0.02}}}}.items():
        (results / k).write_text(json.dumps(v))
    pd.DataFrame({"seed": [0, 0], "type": ["pitch", "time"], "n": [10, 10], "e_tau_star": [4.5, 3.2]}).to_csv(
        results / "exit_by_type.csv", index=False)
    (results / "metrics").mkdir()
    pd.DataFrame({"metric": ["notes_per_s", "mean"], "oa": [0.8, 0.8], "wasserstein": [0.1, 0.1]}).to_csv(
        results / "metrics" / "G20_vs_real.csv", index=False)
    if prereg:
        (results / "prereg.md").write_text("# prereg\n")
        (results / "prereg.sha256").write_text(
            hashlib.sha256((results / "prereg.md").read_bytes()).hexdigest() + "  prereg.md\n")
    return results, runs, data, _load_script("aggregate")


def _run_final(results, data, ag):
    assert ag.main(["--phase", "final", "--data", str(data), "--n-boot", "200", "--no-accounting"]) == 0
    con = pd.read_csv(results / "tables" / "contrasts.csv", keep_default_na=False)
    return (results / "summary.md").read_text(), con.set_index(["regime", "contrast"])


def test_aggregate_final_needs_prereg(tmp_path, monkeypatch, capsys):
    results, _, data, ag = _final_setup(tmp_path, monkeypatch, prereg=False)
    assert ag.main(["--phase", "final", "--data", str(data), "--n-boot", "50", "--no-accounting"]) == 1
    assert "bloqueado" in capsys.readouterr().err and not (results / "summary.md").exists()


def test_aggregate_final(tmp_path, monkeypatch):
    results, runs, data, ag = _final_setup(tmp_path, monkeypatch)
    summ, con = _run_final(results, data, ag)
    for section in ("PRE", "FT", "SCR", "H3", "H4", "H5", "memorización", "ruido de PRE", "OA"):
        assert section in summ, section
    ft_h0 = con.loc[("ft", "G20-G8")]
    assert ft_h0["decision"] == "A<B" and json.loads(ft_h0["per_seed"]) and all(
        x < 0 for x in json.loads(ft_h0["per_seed"]))
    # both CIs present, finite, and around the estimate (true Δ = −0.2)
    for lo, hi in (("lo", "hi"), ("lo_piece", "hi_piece")):
        assert ft_h0[lo] < ft_h0["est"] < ft_h0[hi] < 0 and ft_h0[hi] - ft_h0[lo] < 0.2
    # PRE-noise (|Δ_G8 seeds| ≈ 0.15 > |Δ|/2 for every FT claim): overrides any claimed Δ, H0 included
    # (PLAN §8.2); the title-disjoint check is not applied to H0
    assert ft_h0["final"] == "no robusta al ruido de PRE" and ft_h0["pre_noise"] and ft_h0["subset"] == ""
    for c in ("L4-G8", "L4-G20"):
        row = con.loc[("ft", c)]
        assert row["decision"] in ("A<B", "A>B") and row["pre_noise"]
        assert row["final"] == "no robusta al ruido de PRE" and row["subset"] == "test_title_disjoint"
    noise = pd.read_csv(results / "tables" / "pre_noise.csv")
    assert set(noise["contrast"]) == {"G20-G8", "L4-G8", "L4-G20"} and noise["flag"].all()
    assert "no robusta al ruido de PRE" in summ
    pre = con.loc[("pre", "G20-G8")]
    assert pre["final"] == "A<B" and np.isfinite(float(pre["subset_est"])) and pre["subset"] == "aria_test_lt008"
    # SCR rows are descriptive (seed 0 only for G8: the 3-seed rule needs only L4 and G20 there)
    assert con.xs("scr", level="regime")["descriptive"].all()
    assert con.loc[("scr", "L4-G8"), "final"] == "A<B" and "(descriptivo)" in summ
    assert (con["missing_seeds"] == "").all()
    bpn = pd.read_csv(results / "tables" / "bpn.csv")
    assert {"aria_test", "aria_test_lt008", "test", "test_title_disjoint", "jtd_eval"} <= set(bpn["split"])
    h3 = json.loads((results / "h3.json").read_text())
    assert h3["signs_9"] is True and h3["passes"] is True and h3["label"] == "cumple" and h3["caveat"] is None
    h4 = json.loads((results / "h4.json").read_text())
    assert h4["passes"] is True and h4["label"] == "cumple" and h4["rstar"] == 6 and h4["gain_4_over_1"]
    rho = pd.read_csv(results / "tables" / "rho.csv")
    assert (rho["n_nonfinite"] >= 0).all() and (rho["n_boot"] == 200).all() and "réplicas no finitas" in summ
    mem = pd.read_csv(results / "tables" / "memorization.csv")
    assert "n_nonfinite" in mem.columns and (mem["n_nonfinite"] == 0).all()
    assert (results / "figures" / "r_curves.png").exists() and (results / "figures" / "h5_forest.png").exists()
    assert (results / "tables" / "oa.csv").exists()


def test_aggregate_final_title_robustness_and_missing_seeds(tmp_path, monkeypatch):
    results, _, data, ag = _final_setup(tmp_path, monkeypatch, g8s1_ft=3.0, scr_l4_title_shift=True,
                                        skip=("ft_L4_s2",), skip_evals=(("ft_Lr_s2", 8),))
    summ, con = _run_final(results, data, ag)
    # SCR: L4 wins on the full test, loses on the title-disjoint subset -> "no robusta al solapamiento ..."
    for c in ("L4-G8", "L4-G20"):
        row = con.loc[("scr", c)]
        assert row["decision"] == "A<B" and float(row["subset_est"]) > 0
        assert row["final"] == "no robusta al solapamiento de composiciones"
    assert "no robusta al solapamiento de composiciones" in summ
    # FT with ft_L4_s2 missing: no claim on the L4 contrasts, H0 unaffected
    for c in ("L4-G8", "L4-G20"):
        row = con.loc[("ft", c)]
        assert row["decision"] == row["final"] == "no distinguible (faltan semillas)"
        assert json.loads(row["missing_seeds"]) == {"L4": [2]}
    assert con.loc[("ft", "G20-G8"), "final"] == "A<B"
    h3 = json.loads((results / "h3.json").read_text())
    assert h3["passes"] is None and h3["signs_9"] is None and h3["label"] == "no evaluada (faltan semillas)"
    assert h3["missing_seeds"] == {"ft_L4": [2]} and "H3: no evaluada (faltan semillas)" in summ
    rho = pd.read_csv(results / "tables" / "rho.csv").set_index("regime")
    assert rho.loc["ft", "vs_text"] == "no evaluado (faltan semillas)"
    # H4: Lr seed 2 lacks r = 8 only -> not evaluated (no mixing of seed and depth effects)
    h4 = json.loads((results / "h4.json").read_text())
    assert h4["passes"] is None and h4["label"] == "no evaluada (faltan semillas)" and h4["missing_seeds"] == {"8": [2]}
    assert "H4: no evaluada (faltan semillas)" in summ


def test_aggregate_h3_decided_by_scr32(tmp_path, monkeypatch):
    """PLAN §7.5 amendment: SCR-32 decides H3 and the 16-epoch reading is reported next to it."""
    results, _, data, ag = _final_setup(tmp_path, monkeypatch, scr32_level={"L4": 3.6, "G20": 3.2})
    summ, con = _run_final(results, data, ag)
    h3, h16 = (json.loads((results / f).read_text()) for f in ("h3.json", "h3_scr16.json"))
    assert h3["passes"] is False and h3["delta_scr"] == pytest.approx(0.4, abs=0.05)
    assert h16["passes"] is True and h16["delta_scr"] == pytest.approx(-0.15, abs=0.05)
    assert "Principal, SCR-32: " in summ and "Plan original, SCR a 16 épocas: " in summ
    assert "H3: no cumple" in summ and "H3: cumple" in summ
    assert con.loc[("scr32", "L4-G20"), "descriptive"] and ("scr32", "G20-G8") not in con.index


def test_aggregate_h3_waits_for_scr32(tmp_path, monkeypatch):
    """Without the SCR-32 evaluations H3 has no verdict: the 16-epoch runs never stand in for them."""
    skip = tuple(f"scr32_{a}_s{s}" for a in ("L4", "G20") for s in (0, 1, 2))
    results, _, data, ag = _final_setup(tmp_path, monkeypatch, skip=skip)
    summ, _ = _run_final(results, data, ag)
    assert not (results / "h3.json").exists() and "Principal, SCR-32: _(sin datos)_" in summ


def test_aggregate_final_recurrence_ignored(tmp_path, monkeypatch):
    rec = {a: {**v, "ignored": True} for a, v in REC_PRE_OK.items()}
    results, runs, data, ag = _final_setup(tmp_path, monkeypatch, rec_pre=rec)
    summ, con = _run_final(results, data, ag)
    h4 = json.loads((results / "h4.json").read_text())
    assert h4["passes"] is None and h4["label"] == "no interpretable" and "H4: no interpretable" in summ
    for (regime, c), row in con.iterrows():
        assert row["caveat"] == ("el looped no usó la recurrencia" if "L4" in c else ""), (regime, c)
    assert (pd.read_csv(results / "tables" / "rho.csv")["caveat"] == "el looped no usó la recurrencia").all()
    assert json.loads((results / "h3.json").read_text())["caveat"] == "el looped no usó la recurrencia"
    # an arm absent from recurrence_pre.json has no flag: KeyError, not a silent "ok"
    (results / "recurrence_pre.json").write_text(json.dumps({"L4": REC_PRE_OK["L4"]}))
    with pytest.raises(KeyError):
        ag.Final(runs, results, data, 10, 0).rec_ok("Lr")


def test_aggregate_accounting(tmp_path, monkeypatch):
    results, runs, data, ag = _final_setup(tmp_path, monkeypatch)
    # §6.4 accounting from config.yaml + log.csv (models built on the meta device)
    import yaml
    for arm, model in (("G8", {"arch": "gpt", "n_layers": 8, "init_depth": 8}), ("Lr", {"arch": "looped"})):
        (runs / f"pre_{arm}" / "config.yaml").write_text(yaml.safe_dump({"name": f"pre_{arm}", "model": model}))
        pd.DataFrame({"tokens": [1e6, 2e6], "tok_s": [1e4, 1e4], "mem_gb": [5.0, 6.0]}).to_csv(
            runs / f"pre_{arm}" / "log.csv", index=False)
    acc = ag.accounting(ag.Final(runs, results, data, 10, 0))
    lr = acc[(acc.arm == "Lr") & (acc.regime == "pre")].set_index("r")
    assert set(lr.index) == {4, 6}  # r = 4 and r*
    assert lr.loc[6, "params_effective"] > lr.loc[4, "params_effective"] > lr.loc[4, "params_non_embedding"]
    g8 = acc[(acc.arm == "G8") & (acc.regime == "pre")].iloc[0]
    assert g8["train_tokens"] == 2e6 and g8["peak_mem_gb"] == 6.0 and g8["gpu_hours_est"] == pytest.approx(2e6 / 1e4 / 3600)
