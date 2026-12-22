"""Orchestration (Task 17): make_configs, run_queue, select_lr, select_ft, cleanup and the phase-0 D rule."""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from jazzloop.config import RunConfig, load_config

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("G8", "L4", "G20", "Lr")
LOOPED_ONLY = {"prelude", "core", "coda", "r_mode", "r_fixed", "r_mean", "r_sigma", "r_cap", "bptt_max",
               "adapter_init", "core_norm"}
LR = {"G8": 1.6e-3, "L4": 4e-4, "G20": 8e-4, "Lr": 4e-4}
BATCH = 64 * 2048


def _script(name):
    spec = importlib.util.spec_from_file_location(f"orch_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mc():
    return _script("make_configs")


@pytest.fixture(scope="module")
def sl():
    return _script("select_lr")


def _wjson(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def _rc(plan="original", passes=True):
    inj = ("sandwich", "random") if plan == "B" else ("pre", "identity_e")
    arm = {"lr": 4e-4, "bpn_r1": 3.0, "bpn_r4": 2.8, "rel_gap": 0.07, "wh_we_ratio": 0.2, "triggered": False}
    return {"plan": plan, "passes": passes, "recurrence_ignored": plan == "none", "core_norm": inj[0],
            "adapter_init": inj[1], "arms": {"L4": dict(arm), "Lr": dict(arm)}}


def _pre_run(root: Path, name: str, lr: float, mark: str = "DONE") -> None:
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"name": name, "lr": lr, "model": {"dropout": 0.0}}))
    (d / mark).write_text("x\n")


def _fixtures(root: Path, plan="original", passes=True) -> None:
    """P28: the result jsons (P25 schemas) and the PRE runs the later phases read."""
    res = root / "results"
    _wjson(res / "phase0_bench.json", {"D": 2_000_000_000})
    _wjson(res / "lr_choice.json", {**LR, "plan": plan})
    _wjson(res / "recurrence_check.json", _rc(plan, passes))
    choice = {"branch_epoch": 2, "val_bpn": 3.1, "tokens_seen": 1000}
    _wjson(res / "ft_choice.json", {a: {"run": f"ft_{a}_lr0.3_do0.1", "lr": 0.3 * LR[a], "dropout": 0.1, **choice}
                                    for a in ARMS})
    scr = {a: {"run": f"scr_{a}_lr1_do0.1", "lr": LR[a], "dropout": 0.1, **choice} for a in ("G8", "Lr")}
    scr |= {a: {"run": f"scr_{a}_lr0.5_do0.3", "lr": 0.5 * LR[a], "dropout": 0.3, **choice} for a in ("L4", "G20")}
    _wjson(res / "scr_choice.json", scr)
    for a in ARMS:
        _pre_run(root, f"pre_{a}", LR[a])
    _pre_run(root, "pre_G8s1", LR["G8"])
    _aria_pieces(root, [1_500_000_000, 700_000_000, 900_000_000], [True, True, False])  # P-all 2.2e9 = 1.1 D


def _aria_pieces(root: Path, n_tokens, in_pool) -> None:
    import pandas as pd
    d = root / "data" / "corpus" / "aria"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(n_tokens=n_tokens, in_pool=in_pool)).to_parquet(d / "pieces.parquet")


def _make(mc, root: Path, phase: str, *extra) -> list[dict]:
    assert mc.main(["--phase", phase, "--root", str(root), "--results", str(root / "results"), *extra]) == 0
    lines = (root / "queues" / f"{phase}.txt").read_text().split()
    cfgs = [yaml.safe_load((root / ln).read_text()) for ln in lines]
    assert [Path(ln).stem for ln in lines] == [c["name"] for c in cfgs]
    assert all(ln == f"configs/{c['name']}.yaml" for ln, c in zip(lines, cfgs))
    return cfgs


def _arm_of(name: str) -> str:
    return name.split("_")[1].replace("s1", "").rstrip("B")


def _check_models(cfgs) -> None:
    for c in cfgs:
        m, arm = c["model"], _arm_of(c["name"])
        if m["arch"] == "gpt":
            assert not LOOPED_ONLY & set(m), c["name"]
            assert m["init_depth"] == m["n_layers"] == {"G8": 8, "G20": 20}.get(arm, 8)  # P17
        else:
            assert m["init_depth"] == 20
            assert m["r_mode"] == ("fixed" if arm == "L4" else "pln")


def _arm_order(cfgs) -> list[str]:
    out = []
    for c in cfgs:
        a = _arm_of(c["name"])
        if not out or out[-1] != a:
            out.append(a)
    return out


def test_make_configs_counts(mc, tmp_path):
    _fixtures(tmp_path)
    fields = {f for f in RunConfig.__dataclass_fields__}

    smoke = _make(mc, tmp_path, "smoke", "--overfit-piece", "7")
    assert [c["name"] for c in smoke] == ["smoke_gpt512", "smoke_Lr_overfit"]
    g, o = smoke
    assert g["model"] == {"arch": "gpt", "d": 512, "n_heads": 8, "d_ff": 1376, "n_layers": 8, "init_depth": 8,
                          "dropout": 0.0}
    assert (g["train_set"], g["augment"], g["total_tokens"], g["lr"], g["warmup_steps"]) == \
        ("pijama", True, 150_000_000, 1e-3, 150)
    assert o["piece_ids"] == [7] and o["val_sets"] == [] and o["augment"] is False
    assert (o["total_tokens"], o["lr"], o["model"]["dropout"], o["model"]["r_mode"]) == (300 * BATCH, 5e-4, 0.0, "pln")

    sweep = _make(mc, tmp_path, "sweep")
    assert len(sweep) == 16 and _arm_order(sweep) == list(ARMS)
    assert [c["name"] for c in sweep[:4]] == ["sweep_G8_lr4e-4", "sweep_G8_lr8e-4", "sweep_G8_lr1.6e-3",
                                             "sweep_G8_lr3.2e-3"]
    assert [c["lr"] for c in sweep if c["name"].startswith("sweep_G20_")] == [2e-4, 4e-4, 8e-4, 1.6e-3]
    assert [c["lr"] for c in sweep if c["name"].startswith("sweep_Lr_")] == [1e-4, 2e-4, 4e-4, 8e-4]
    assert all((c["regime"], c["total_tokens"], c["warmup_steps"], c["train_set"]) ==
               ("sweep", 200_000_000, 150, "aria") for c in sweep)

    pre = _make(mc, tmp_path, "pre")
    assert [c["name"] for c in pre] == ["pre_G8", "pre_L4", "pre_G20", "pre_Lr", "pre_G8s1"]
    assert [c["model_seed"] for c in pre] == [0, 0, 0, 0, 1]
    assert [c["lr"] for c in pre] == [LR["G8"], LR["L4"], LR["G20"], LR["Lr"], LR["G8"]]
    assert all((c["total_tokens"], c["warmup_steps"], c["final_dtype"], c["keep_decay_start"]) ==
               (2_000_000_000, 1000, "fp32", True) for c in pre)

    ft = _make(mc, tmp_path, "ft")
    assert len(ft) == 16 and _arm_order(ft) == list(ARMS)
    assert [c["name"] for c in ft[:4]] == ["ft_G8_lr0.1_do0", "ft_G8_lr0.1_do0.1", "ft_G8_lr0.3_do0",
                                          "ft_G8_lr0.3_do0.1"]
    for c in ft:
        a = _arm_of(c["name"])
        f, p = float(c["name"].split("_lr")[1].split("_do")[0]), float(c["name"].split("_do")[1])
        assert c["init_from"] == f"runs/pre_{a}/final.pt"
        assert c["lr"] == pytest.approx(f * LR[a]) and c["model"]["dropout"] == p
        assert (c["branch_epochs"], c["seed"], c["warmup_steps"], c["augment"]) == ([1, 2, 4], 0, 100, True)

    fts = _make(mc, tmp_path, "ft_seeds")
    assert [c["name"] for c in fts] == [f"ft_{a}_s{s}" for a in ARMS for s in (1, 2)] + ["ft_G8s1"]
    assert [c["seed"] for c in fts] == [1, 2] * 4 + [0]
    assert fts[-1]["init_from"] == "runs/pre_G8s1/final.pt" and fts[-1]["lr"] == pytest.approx(0.3 * LR["G8"])
    assert all(c["model"]["dropout"] == 0.1 and c["lr"] == pytest.approx(0.3 * LR[_arm_of(c["name"])])
               for c in fts)


    scr = _make(mc, tmp_path, "scr")
    assert len(scr) == 10 and _arm_order(scr) == list(ARMS)
    assert [c["name"] for c in scr if "G8" in c["name"] or "Lr" in c["name"]] == ["scr_G8_lr1_do0.1",
                                                                                  "scr_Lr_lr1_do0.1"]
    assert sorted(c["name"] for c in scr if "_G20_" in c["name"]) == sorted(
        f"scr_G20_lr{f}_do{p}" for f in ("1", "0.5") for p in ("0.1", "0.3"))
    assert all((c["branch_epochs"], c["train_subset_tokens"], c["warmup_steps"], c["seed"]) ==
               ([2, 4, 8, 16], 2_000_000, 200, 0) and "init_from" not in c for c in scr)
    assert next(c for c in scr if c["name"] == "scr_L4_lr0.5_do0.3")["lr"] == pytest.approx(0.5 * LR["L4"])

    scrs = _make(mc, tmp_path, "scr_seeds")
    assert [c["name"] for c in scrs] == ["scr_L4_s1", "scr_L4_s2", "scr_G20_s1", "scr_G20_s2"]
    assert all(c["model"]["dropout"] == 0.3 and c["lr"] == pytest.approx(0.5 * LR[_arm_of(c["name"])])
               for c in scrs)

    s32 = _make(mc, tmp_path, "scr32")  # PLAN §7.5 amendment: chosen config, one more branch, new names
    assert [c["name"] for c in s32] == [f"scr32_{a}_s{s}" for a in ("L4", "G20") for s in (0, 1, 2)]
    assert [c["seed"] for c in s32] == [0, 1, 2] * 2
    assert all(c["branch_epochs"] == [2, 4, 8, 16, 32] for c in s32) and scrs[0]["branch_epochs"] == [2, 4, 8, 16]
    drop = ("name", "branch_epochs")
    assert [{k: v for k, v in c.items() if k not in drop} for c in s32 if c["seed"]] == [
        {k: v for k, v in c.items() if k not in drop} for c in scrs]

    phases = {"smoke": smoke, "sweep": sweep, "pre": pre, "ft": ft, "ft_seeds": fts, "scr": scr,
              "scr_seeds": scrs, "scr32": s32}
    for ph, cfgs in phases.items():
        _check_models(cfgs)
        halve = ph in ("pre", "ft_seeds", "scr_seeds", "scr32")
        assert all(c["on_diverge"] == ("halve_lr" if halve else "drop") for c in cfgs), ph
        assert all(set(c) <= fields for c in cfgs), ph
        if ph not in ("ft", "ft_seeds"):  # ft's init_from points into tmp_path, not the project
            for c in cfgs:
                assert load_config(tmp_path / "configs" / f"{c['name']}.yaml").name == c["name"]


def test_make_configs_pre_needs_pool_for_D(mc, tmp_path, capsys):
    """M2: PLAN §10 Phase 1 exit criterion, P-all >= 1.1 D (in_pool tokens of the Aria pieces)."""
    _fixtures(tmp_path)
    args = ["--phase", "pre", "--root", str(tmp_path), "--results", str(tmp_path / "results")]
    _aria_pieces(tmp_path, [1_500_000_000, 699_999_999, 900_000_000], [True, True, False])
    assert mc.main(args) == 1
    assert "in_pool" in capsys.readouterr().err and not (tmp_path / "queues" / "pre.txt").exists()
    (tmp_path / "data" / "corpus" / "aria" / "pieces.parquet").unlink()
    assert mc.main(args) == 1
    assert "pieces.parquet" in capsys.readouterr().err
    _aria_pieces(tmp_path, [1_500_000_000, 700_000_000], [True, True])
    assert mc.main(args) == 0


def test_make_configs_lr_micro4_when_bench_says_so(mc, tmp_path):
    """M3: lr_fits_micro8 false in phase0_bench.json -> every Lr config trains with micro-batch 4 x accum 16."""
    _fixtures(tmp_path)
    for ph in ("sweep", "pre", "ft"):  # lr_fits_micro8 absent: the defaults (base.yaml 8 x 8) stay
        assert not any({"micro_bs", "accum"} & set(c) for c in _make(mc, tmp_path, ph))
    _wjson(tmp_path / "results" / "phase0_bench.json", {"D": 2_000_000_000, "lr_fits_micro8": False})
    for ph in ("smoke", "sweep", "pre", "ft", "ft_seeds", "scr"):
        cfgs = _make(mc, tmp_path, ph, *(("--overfit-piece", "7") if ph == "smoke" else ()))
        for c in cfgs:
            if "Lr" in c["name"]:
                assert (c["micro_bs"], c["accum"]) == (4, 16), c["name"]
                if ph not in ("ft", "ft_seeds"):  # ft's init_from points into tmp_path, not the project
                    assert load_config(tmp_path / "configs" / f"{c['name']}.yaml").micro_bs == 4
            else:
                assert "micro_bs" not in c and "accum" not in c, c["name"]
        assert any("Lr" in c["name"] for c in cfgs)
    _wjson(tmp_path / "results" / "phase0_bench.json", {"D": 2_000_000_000, "lr_fits_micro8": True})
    assert not any("micro_bs" in c for c in _make(mc, tmp_path, "sweep"))


def test_make_configs_ft_uses_restarted_pre(mc, tmp_path):
    """P27: a PRE run restarted after DIVERGED starts FT from <name>_lr2 and its LR is the FT base."""
    _fixtures(tmp_path)
    (tmp_path / "runs" / "pre_L4" / "DONE").unlink()
    (tmp_path / "runs" / "pre_L4" / "DIVERGED").write_text("x\n")
    _pre_run(tmp_path, "pre_L4_lr2", LR["L4"] / 2)
    ft = _make(mc, tmp_path, "ft")
    l4 = [c for c in ft if c["name"].startswith("ft_L4_")]
    assert all(c["init_from"] == "runs/pre_L4_lr2/final.pt" for c in l4)
    assert l4[0]["lr"] == pytest.approx(0.1 * LR["L4"] / 2)
    # derived LRs are rounded: G8's factor on a pre_G8s1 LR of 7e-4 is 0.00020999999999999998 unrounded
    _pre_run(tmp_path, "pre_G8s1", 7e-4)
    fts = _make(mc, tmp_path, "ft_seeds")
    assert fts[-1]["name"] == "ft_G8s1" and fts[-1]["lr"] == 0.00021
    assert "lr: 0.00021\n" in (tmp_path / "configs" / "ft_G8s1.yaml").read_text()
    (tmp_path / "runs" / "pre_L4_lr2" / "DONE").unlink()  # restart not finished: refuse
    assert mc.main(["--phase", "ft", "--root", str(tmp_path), "--results", str(tmp_path / "results")]) != 0


def test_make_configs_planb_propagates(mc, tmp_path):
    _fixtures(tmp_path, plan="B", passes=True)
    for ph in ("pre", "ft", "ft_seeds", "scr", "scr_seeds", "scr32"):
        cfgs = _make(mc, tmp_path, ph)
        for c in cfgs:
            m = c["model"]
            if _arm_of(c["name"]) in ("L4", "Lr"):
                assert (m["core_norm"], m["adapter_init"]) == ("sandwich", "random"), c["name"]
            else:
                assert m["arch"] == "gpt" and not LOOPED_ONLY & set(m), c["name"]
    planb = _make(mc, tmp_path, "sweep_planb")
    assert [c["name"] for c in planb] == [f"sweep_{a}B_lr{x}" for a in ("L4", "Lr")
                                          for x in ("2.5e-5", "5e-5", "1e-4", "2e-4")]  # P26
    assert all((c["model"]["core_norm"], c["model"]["adapter_init"], c["on_diverge"]) == ("sandwich", "random", "drop")
               for c in planb)
    # plan B requested but its sweep not done yet: later phases refuse
    _wjson(tmp_path / "results" / "recurrence_check.json", _rc("B", passes=False))
    assert mc.main(["--phase", "pre", "--root", str(tmp_path), "--results", str(tmp_path / "results")]) != 0
    # plan "none": back to the original configuration
    _wjson(tmp_path / "results" / "recurrence_check.json", _rc("none", passes=False))
    pre = _make(mc, tmp_path, "pre")
    assert all((c["model"]["core_norm"], c["model"]["adapter_init"]) == ("pre", "identity_e")
               for c in pre if c["model"]["arch"] == "looped")


# ---------------------------------------------------------------- select_lr

def _sweep_run(root: Path, name: str, bpn: float, r1: float | None = None, wh: float = 0.3,
               mark: str = "DONE") -> None:
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    looped = r1 is not None
    rows = ["step,tokens,phase,set,r,stride,bpn", f"500,1,slow,aria_val,{4 if looped else ''},2048,9.9"]
    if mark == "DONE":
        rows.append(f"1526,2,final,aria_val,{4 if looped else ''},2048,{bpn}")
        if looped:
            rows += [f"1526,2,final,aria_val,1,2048,{r1}", "1526,2,final,aria_val,8,2048,2.0",
                     f"1526,2,final,pijama_val,4,2048,{bpn + 1}"]
    (d / "val.csv").write_text("\n".join(rows) + "\n")
    if looped:
        (d / "monitors.csv").write_text("step,phase,r,state_norm,token_cos,wh_we_ratio\n"
                                        f"99,stable,4,1 2 3 4,0.5,0.01\n1499,decay,4,1 2 3 4,0.5,{wh}\n")
    (d / mark).write_text("x\n")


GOOD = {"G8": {4e-4: 3.0, 8e-4: 2.9, 1.6e-3: 2.8, 3.2e-3: 2.85},
        "G20": {2e-4: 2.9, 4e-4: 2.7, 8e-4: 2.6, 1.6e-3: 2.65},
        "L4": {1e-4: 2.9, 2e-4: 2.7, 4e-4: 2.65, 8e-4: 2.75},
        "Lr": {1e-4: 2.95, 2e-4: 2.72, 4e-4: 2.66, 8e-4: 2.8}}


def _sweep(root: Path, table: dict, gap: float = 0.10, B: str = "") -> None:
    fmt = __import__("jazzloop.runs", fromlist=["fmt_lr"]).fmt_lr
    for arm, by_lr in table.items():
        for lr, b in by_lr.items():
            _sweep_run(root, f"sweep_{arm}{B if arm in ('L4', 'Lr') else ''}_lr{fmt(lr)}", b,
                       r1=b * (1 + gap) if arm in ("L4", "Lr") else None)


def _sel(sl, root):
    return sl.main(["--root", str(root), "--results", str(root / "results")])


def _read(root, name):
    return json.loads((root / "results" / name).read_text())


def test_select_lr_edge_rule_iterated(mc, sl, tmp_path):
    root = tmp_path / "a"
    _make(mc, root, "sweep")
    table = {**GOOD, "G8": {4e-4: 3.0, 8e-4: 2.9, 1.6e-3: 2.8, 3.2e-3: 2.7}}  # G8 best at the upper edge
    _sweep(root, table)
    assert _sel(sl, root) == 2
    assert _read(root, "sweep_ext.json")["runs"] == [
        {"name": "sweep_G8_lr6.4e-3", "arm": "G8", "lr": 6.4e-3, "planb": False}]
    assert not (root / "results" / "lr_choice.json").exists()
    assert [c["name"] for c in _make(mc, root, "sweep_ext")] == ["sweep_G8_lr6.4e-3"]
    _sweep_run(root, "sweep_G8_lr6.4e-3", 2.6)
    assert _sel(sl, root) == 2
    assert [r["name"] for r in _read(root, "sweep_ext.json")["runs"]] == ["sweep_G8_lr1.28e-2"]
    _make(mc, root, "sweep_ext")
    _sweep_run(root, "sweep_G8_lr1.28e-2", 2.5)
    assert _sel(sl, root) == 0  # two extensions: the edge is chosen
    lc = _read(root, "lr_choice.json")
    assert lc == {"G8": 1.28e-2, "G20": 8e-4, "L4": 4e-4, "Lr": 4e-4, "plan": "original"}
    rc = _read(root, "recurrence_check.json")
    assert (rc["plan"], rc["passes"], rc["recurrence_ignored"], rc["core_norm"], rc["adapter_init"]) == \
        ("original", True, False, "pre", "identity_e")
    assert rc["arms"]["L4"]["lr"] == 4e-4 and rc["arms"]["L4"]["triggered"] is False

    # the lower edge, and a neighbour that diverges stops the rule
    root = tmp_path / "b"
    _make(mc, root, "sweep")
    _sweep(root, {**GOOD, "L4": {1e-4: 2.6, 2e-4: 2.7, 4e-4: 2.8, 8e-4: 2.9}})
    assert _sel(sl, root) == 2
    assert _read(root, "sweep_ext.json")["runs"] == [{"name": "sweep_L4_lr5e-5", "arm": "L4", "lr": 5e-5,
                                                      "planb": False}]
    _make(mc, root, "sweep_ext")
    _sweep_run(root, "sweep_L4_lr5e-5", 0.0, mark="DIVERGED")
    assert _sel(sl, root) == 0
    assert _read(root, "lr_choice.json")["L4"] == 1e-4


def test_select_lr_recurrence_check(mc, sl, tmp_path):
    _make(mc, tmp_path, "sweep")
    _sweep(tmp_path, GOOD, gap=0.10)
    _sweep_run(tmp_path, "sweep_L4_lr4e-4", 2.65, r1=2.65 * 1.005, wh=0.9)  # r=1 within 0.5 % of r=4
    assert _sel(sl, tmp_path) == 5
    rc = _read(tmp_path, "recurrence_check.json")
    assert (rc["plan"], rc["passes"], rc["recurrence_ignored"]) == ("B", False, False)
    assert set(rc) == {"plan", "passes", "recurrence_ignored", "core_norm", "adapter_init", "arms"}  # P25
    l4 = rc["arms"]["L4"]
    assert set(l4) == {"lr", "bpn_r1", "bpn_r4", "rel_gap", "wh_we_ratio", "triggered"}
    assert l4["triggered"] is True and l4["wh_we_ratio"] == 0.9 and l4["rel_gap"] == pytest.approx(0.005)
    assert rc["arms"]["Lr"]["triggered"] is False
    assert not (tmp_path / "results" / "lr_choice.json").exists()

    assert len(_make(mc, tmp_path, "sweep_planb")) == 8
    planb = {"L4": {2.5e-5: 2.9, 5e-5: 2.8, 1e-4: 2.7, 2e-4: 2.75},
             "Lr": {2.5e-5: 2.9, 5e-5: 2.8, 1e-4: 2.7, 2e-4: 2.8}}
    _sweep(tmp_path, planb, gap=0.002, B="B")  # plan B ignores the recurrence too
    assert _sel(sl, tmp_path) == 0
    rc = _read(tmp_path, "recurrence_check.json")
    assert (rc["plan"], rc["passes"], rc["recurrence_ignored"], rc["core_norm"], rc["adapter_init"]) == \
        ("none", False, True, "pre", "identity_e")
    lc = _read(tmp_path, "lr_choice.json")
    assert lc == {"G8": 1.6e-3, "G20": 8e-4, "L4": 4e-4, "Lr": 4e-4, "plan": "none"}  # original configuration

    _sweep(tmp_path, planb, gap=0.05, B="B")  # rerun with plan B using the recurrence: plan B is adopted
    assert _sel(sl, tmp_path) == 0
    rc = _read(tmp_path, "recurrence_check.json")
    assert (rc["plan"], rc["passes"], rc["recurrence_ignored"], rc["core_norm"], rc["adapter_init"]) == \
        ("B", True, False, "sandwich", "random")
    assert _read(tmp_path, "lr_choice.json") == {"G8": 1.6e-3, "G20": 8e-4, "L4": 1e-4, "Lr": 1e-4, "plan": "B"}


def test_select_lr_refuses_incomplete_sweep(mc, sl, tmp_path):
    _make(mc, tmp_path, "sweep")
    _sweep(tmp_path, {a: v for a, v in GOOD.items() if a != "Lr"})
    assert _sel(sl, tmp_path) == 1


# ---------------------------------------------------------------- select_ft

def _ft_run(root: Path, name: str, lr: float, dropout: float, bpns: list[float], mark="DONE") -> None:
    d = root / "runs" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"name": name, "lr": lr, "model": {"dropout": dropout}}))
    rows = ["b_epoch,b_step,branch_len,val_bpn,train_bpn,tokens_seen"]
    rows += [f"{e},{e * 160},{e * 32},{b},,{e * 192 * BATCH}" for e, b in zip((1, 2, 4), bpns)]
    (d / "branches.csv").write_text("\n".join(rows) + "\n")
    for m in ("DONE", "DIVERGED"):
        (d / m).unlink(missing_ok=True)
    (d / mark).write_text("x\n")


def test_select_ft_choice_and_symlink(mc, tmp_path):
    sf = _script("select_ft")
    _fixtures(tmp_path)
    for c in _make(mc, tmp_path, "ft"):
        _ft_run(tmp_path, c["name"], c["lr"], c["model"]["dropout"], [3.3, 3.2, 3.25])
    _ft_run(tmp_path, "ft_L4_lr0.3_do0", 0.3 * LR["L4"], 0.0, [3.1, 3.0, 3.05])
    _ft_run(tmp_path, "ft_L4_lr0.1_do0.1", 0.1 * LR["L4"], 0.1, [2.0, 2.0, 2.0], mark="DIVERGED")
    args = ["--regime", "ft", "--root", str(tmp_path), "--results", str(tmp_path / "results")]
    assert sf.main(args) == 0
    ch = _read(tmp_path, "ft_choice.json")
    assert set(ch) == set(ARMS) and all(set(v) == {"run", "lr", "dropout", "branch_epoch", "val_bpn", "tokens_seen"}
                                        for v in ch.values())
    assert ch["L4"] == {"run": "ft_L4_lr0.3_do0", "lr": pytest.approx(0.3 * LR["L4"]), "dropout": 0.0,
                        "branch_epoch": 2, "val_bpn": 3.0, "tokens_seen": 2 * 192 * BATCH}
    link = tmp_path / "runs" / "ft_L4_s0"
    assert link.is_symlink() and link.resolve() == (tmp_path / "runs" / "ft_L4_lr0.3_do0").resolve()
    assert sf.main(args) == 0  # idempotent: the link is replaced
    assert link.resolve() == (tmp_path / "runs" / "ft_L4_lr0.3_do0").resolve()
    (tmp_path / "runs" / "ft_G8_lr0.1_do0" / "DONE").unlink()  # unfinished grid run: refuse
    assert sf.main(args) == 1
    (tmp_path / "runs" / "ft_G8_lr0.1_do0" / "DONE").write_text("x\n")
    # a real directory where a link must go: refuse before any link or json changes (no partial state)
    (tmp_path / "results" / "ft_choice.json").unlink()
    for a in ARMS:
        (tmp_path / "runs" / f"ft_{a}_s0").unlink()
    (tmp_path / "runs" / "ft_Lr_s0").mkdir()
    assert sf.main(args) == 1
    assert not (tmp_path / "results" / "ft_choice.json").exists()
    assert not any((tmp_path / "runs" / f"ft_{a}_s0").is_symlink() for a in ARMS)


# ---------------------------------------------------------------- static guard check

def guard_violations(src: str) -> list[str]:
    """Calls that could pass ``model_free=True``: the keyword with anything but literal False, and ``.ids(...)``
    with >= 2 positional arguments (model_free positionally) or ``**`` keyword unpacking."""
    out = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "model_free" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                out.append(f"line {node.lineno}: model_free keyword")
        if isinstance(node.func, ast.Attribute) and node.func.attr == "ids":
            if len(node.args) >= 2:
                out.append(f"line {node.lineno}: .ids() with {len(node.args)} positional arguments")
            if any(kw.arg is None for kw in node.keywords):
                out.append(f"line {node.lineno}: .ids() with ** keyword unpacking")
    return out


def test_model_scripts_never_bypass_guard():
    """No model-loading script can pass ``model_free=True`` (docstrings may mention it)."""
    for name in ("evaluate", "generate", "make_prompts", "exit_analysis", "adaptive_decode", "music_metrics",
                 "listening_test"):
        assert guard_violations((ROOT / "scripts" / f"{name}.py").read_text()) == [], name
    # the checker itself catches every form
    assert guard_violations("s.ids('test', model_free=True)")
    assert guard_violations("f(model_free=flag)")
    assert guard_violations("s.ids('all', True)")
    assert guard_violations("s.ids('all', **kw)")
    assert not guard_violations("s.ids('val')\ns.ids('val', model_free=False)\nf(**kw)\n'model_free=True'")


# ---------------------------------------------------------------- run_queue

DUMMY = """
import json, sys, pathlib, yaml
cfg = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text())
root = pathlib.Path(sys.argv[2])
name = cfg["name"]
trace = root / "trace.txt"
prev = trace.read_text().split().count(name) if trace.exists() else 0
with open(trace, "a") as f:
    f.write(f"{name}\\n")
(root / "lrs.txt").open("a").write(f"{name} {cfg['lr']}\\n")
codes = json.loads((root / "plan.json").read_text()).get(name, [0])
code = codes[min(prev, len(codes) - 1)]
if code == 2:  # crashes before creating its run directory
    sys.exit(code)
d = root / "runs" / name
d.mkdir(parents=True, exist_ok=True)
mark = {0: "DONE", 3: "DIVERGED", 4: "DISKFULL"}.get(code)
if mark:
    (d / mark).write_text("x")
sys.exit(code)
"""


def _queue(root: Path, specs: dict, plan: dict, qname="q"):
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "queues").mkdir(parents=True, exist_ok=True)
    for name, od in specs.items():
        (root / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(
            {"name": name, "regime": "pre", "lr": 4e-4, "on_diverge": od, "model": {"arch": "gpt"}}))
    q = root / "queues" / f"{qname}.txt"
    q.write_text("".join(f"configs/{n}.yaml\n" for n in specs))
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "dummy.py").write_text(DUMMY)
    return q, ["--root", str(root), "--cmd", f"{sys.executable} {root / 'dummy.py'} {{cfg}} {root}",
               "--check-cmd", "true"]


def _trace(root):
    return (root / "trace.txt").read_text().split()


def test_run_queue_alert_and_restart(tmp_path):
    rq = _script("run_queue")
    specs = {"a": "halve_lr", "b": "drop", "c": "drop", "d": "drop", "e": "drop", "f": "drop"}
    plan = {"a": [3], "a_lr2": [3], "b": [3], "e": [1, 1], "f": [1, 0]}
    q, args = _queue(tmp_path, specs, plan)
    _pre_run(tmp_path, "d", 1e-3)  # already DONE: skipped
    assert rq.main([str(q), *args]) == 0
    assert _trace(tmp_path) == ["a", "b", "c", "e", "e", "f", "f", "a_lr2"]
    runs = tmp_path / "runs"
    assert (runs / "a" / "ALERT").exists() and not (runs / "b" / "ALERT").exists()
    lr2 = yaml.safe_load((tmp_path / "configs" / "a_lr2.yaml").read_text())
    assert lr2["name"] == "a_lr2" and lr2["lr"] == pytest.approx(2e-4) and lr2["on_diverge"] == "halve_lr"
    assert "a_lr2 0.0002" in (tmp_path / "lrs.txt").read_text()
    assert not (tmp_path / "configs" / "b_lr2.yaml").exists()
    assert (runs / "e" / "ALERT").exists() and not (runs / "f" / "ALERT").exists()  # retried once
    assert (runs / "a_lr2" / "ALERT").exists() and not (tmp_path / "configs" / "a_lr2_lr2.yaml").exists()
    lines = q.read_text().split()
    assert lines.count("configs/a_lr2.yaml") == 1 and len(lines) == 7
    log = (tmp_path / "queues" / "q.log").read_text()
    assert "b" in log and "DIVERGED" in log
    # a second pass: only the unmarked run (e, crashed twice) is tried again; nothing is appended again
    assert rq.main([str(q), *args]) == 0
    assert _trace(tmp_path)[8:] == ["e", "e"] and q.read_text().split() == lines


def test_run_queue_alert_without_run_dir(tmp_path):
    """A run that never created runs/<name>/ gets its ALERT under queues/, not a runs/ directory."""
    rq = _script("run_queue")
    q, args = _queue(tmp_path, {"g": "drop", "h": "drop"}, {"g": [2, 2]})
    assert rq.main([str(q), *args]) == 0
    assert not (tmp_path / "runs" / "g").exists()
    assert "exit 2 twice" in (tmp_path / "queues" / "q.g.ALERT").read_text()
    assert _trace(tmp_path) == ["g", "g", "h"]


def test_run_queue_stops_when_check_env_fails(tmp_path):
    rq = _script("run_queue")
    q, args = _queue(tmp_path, {"x": "drop", "y": "drop"}, {})
    args[args.index("--check-cmd") + 1] = "false"
    assert rq.main([str(q), *args]) == 5
    assert (tmp_path / "queues" / "q.ALERT_ENV").exists()
    assert not (tmp_path / "trace.txt").exists() and not (tmp_path / "runs").exists()
    assert not list((tmp_path / "queues").glob("*.x.ALERT"))
    args[args.index("--check-cmd") + 1] = "true"  # fixed: the restart clears the stale alert and runs
    assert rq.main([str(q), *args]) == 0
    assert not (tmp_path / "queues" / "q.ALERT_ENV").exists() and _trace(tmp_path) == ["x", "y"]


def test_run_queue_stops_on_disk(tmp_path):
    rq = _script("run_queue")
    q, args = _queue(tmp_path, {"x": "drop", "y": "drop"}, {"x": [4]})
    assert rq.main([str(q), *args]) == 4
    assert (tmp_path / "queues" / "q.ALERT_DISK").exists()
    assert _trace(tmp_path) == ["x"]


# ---------------------------------------------------------------- cleanup

def test_cleanup_guards(tmp_path, capsys):
    cu = _script("cleanup")
    args = ["--root", str(tmp_path), "--results", str(tmp_path / "results")]
    tar = tmp_path / "data" / "raw" / "aria" / "aria-midi-v1-pruned-ext.tar.gz"
    tar.parent.mkdir(parents=True)
    tar.write_bytes(b"0" * 1000)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "corpus_stats.md").write_text("x")
    assert cu.main(["--phase", "1", *args]) == 1 and tar.exists()  # no data/corpus/aria/DONE
    (tmp_path / "data" / "corpus" / "aria").mkdir(parents=True)
    (tmp_path / "data" / "corpus" / "aria" / "DONE").write_text("ok\n")
    assert cu.main(["--phase", "1", "--dry-run", *args]) == 0 and tar.exists()
    assert str(tar) in capsys.readouterr().out
    assert cu.main(["--phase", "1", *args]) == 0 and not tar.exists()

    fin = tmp_path / "runs" / "sweep_G8_lr4e-4" / "final.pt"
    fin.parent.mkdir(parents=True)
    fin.write_bytes(b"0" * 10)
    assert cu.main(["--phase", "3", *args]) == 1 and fin.exists()  # no lr_choice.json
    _wjson(tmp_path / "results" / "lr_choice.json", {**LR, "plan": "original"})
    assert cu.main(["--phase", "3", "--dry-run", *args]) == 0 and fin.exists()
    assert str(fin) in capsys.readouterr().out
    assert cu.main(["--phase", "3", *args]) == 0 and not fin.exists()

    runs = tmp_path / "runs"
    for n in ("ft_G8_lr0.1_do0", "ft_G8_lr0.3_do0.1", "scr_G8_lr1_do0.1", "scr_L4_lr1_do0.1"):
        (runs / n).mkdir()
        (runs / n / "best.pt").write_bytes(b"0" * 10)
    (runs / "ft_G8_s0").symlink_to("ft_G8_lr0.3_do0.1")
    choice = {"lr": 1e-4, "dropout": 0.1, "branch_epoch": 2, "val_bpn": 3.0, "tokens_seen": 1}
    _wjson(tmp_path / "results" / "ft_choice.json", {a: {"run": f"ft_{a}_lr0.3_do0.1", **choice} for a in ARMS})
    assert cu.main(["--phase", "5", "--dry-run", *args]) == 0
    assert (runs / "ft_G8_lr0.1_do0" / "best.pt").exists()
    assert cu.main(["--phase", "5", *args]) == 0
    assert not (runs / "ft_G8_lr0.1_do0" / "best.pt").exists()  # not chosen
    assert (runs / "ft_G8_lr0.3_do0.1" / "best.pt").exists()  # chosen
    assert (runs / "scr_L4_lr1_do0.1" / "best.pt").exists()  # no scr_choice.json yet
    assert cu.main(["--phase", "5", *args]) == 0  # idempotent


# ---------------------------------------------------------------- bench: D rule

def test_d_rule():
    bench = _script("bench")
    train = {a: 46_296.3 for a in ARMS}  # 4 arms x 2B tokens = 48.0 h of training alone
    slow = {"G8": {None: 50_000.0}, "G20": {None: 50_000.0}, "L4": {1: 5e4, 4: 5e4, 8: 5e4},
            "Lr": {1: 5e4, 4: 5e4, 8: 5e4}}
    out = bench.d_rule(train, slow)
    assert out["D"] == 1_500_000_000  # validation (~2.2 h at 2B) pushes 2B over 50 h
    # by hand, G8 at 2B: 15258 steps -> 31 evaluations, 8 slow ones; Aria-val 2M and PiJAMA-val 2.7M tokens
    h_g8 = 2e9 / 46_296.3 / 3600 + (31 * 2e6 + 8 * 2.7e6) / 5e4 / 3600
    assert out["hours"]["2000000000"]["G8"] == pytest.approx(h_g8)
    h_l4 = h_g8 + 8 * (2e6 + 2e6) / 5e4 / 3600  # looped: also r = 1 and 8 on Aria-val in slow evaluations
    assert out["hours"]["2000000000"]["L4"] == pytest.approx(h_l4)
    assert out["hours"]["2000000000"]["total"] > 50 >= out["hours"]["1500000000"]["total"]
    fast = {a: {k: 1e12 for k in v} for a, v in slow.items()}
    assert bench.d_rule(train, fast)["D"] == 2_000_000_000
    assert bench.d_rule({a: 1_000.0 for a in ARMS}, fast)["D"] is None
    pmf = bench.lr_pmf()
    assert sum(pmf.values()) == pytest.approx(1.0) and pmf[1] == pytest.approx(0.10, abs=0.01)
    # Lr's training cost averages time per token over the depth distribution
    tps = {1: 1e5, 4: 4e4, 8: 2e4, 12: 1.5e4}
    spt = {r: float(np.interp(r, list(tps), [1 / v for v in tps.values()])) for r in pmf}
    assert bench.lr_train_tps(tps) == pytest.approx(1 / sum(p * spt[r] for r, p in pmf.items()))


def test_bench_oom_retry_outside_except(monkeypatch):
    """An OOM is recorded and the micro-batch-4 retry runs after the except block (no live traceback pinning
    the failed frame); other arms are not retried."""
    import torch

    bench = _script("bench")
    calls = []

    def fake(arm, r, seconds, eval_rs, micro_bs=8, accum=8):
        calls.append((arm, r, micro_bs, accum, sys.exc_info()[0]))
        if micro_bs == 8 and (arm, r) in (("Lr", 8), ("G20", None)):
            raise torch.OutOfMemoryError("fake OOM")
        return {"arm": arm, "r": r, "micro_bs": micro_bs, "accum": accum, "oom": False, "train_tok_s": 1.0,
                "peak_reserved_gb": 23.0 if r == 8 else 10.0}

    monkeypatch.setattr(bench, "_free", lambda: None)
    rows = bench.measure(0.0, bench_fn=fake)
    by = {(r["arm"], r["r"]): r for r in rows}
    assert ("Lr", 8, 4, 16, None) in calls  # retried with micro 4 x accum 16, outside the except block
    assert by[("Lr", 8)]["oom_micro8"] is True and by[("Lr", 8)]["micro_bs"] == 4
    assert by[("G20", None)] == {"arm": "G20", "r": None, "micro_bs": 8, "oom": True}  # GPT arms: no retry
    assert all(c[4] is None for c in calls)


def test_bench_memory_summary():
    bench = _script("bench")
    rows = [{"arm": "Lr", "r": r, "oom": False, "peak_reserved_gb": p} for r, p in ((4, 13.2), (8, 22.6), (12, 21.0))]
    m = bench.memory_summary(rows, 24.0)
    assert m["lr_fits_micro8"] is True and m["plan_b"] is None
    assert m["lr_peak_reserved_gb"] == 22.6 and m["lr_headroom_gb"] == pytest.approx(1.4) and m["low_headroom"]
    rows[1] = {"arm": "Lr", "r": 8, "oom": False, "oom_micro8": True, "micro_bs": 4, "peak_reserved_gb": 15.0}
    m = bench.memory_summary(rows, 24.0)  # the OOM at r = 8 (not r = 12) decides
    assert m["lr_fits_micro8"] is False and m["plan_b"] == bench.PLAN_B and not m["low_headroom"]


def test_exit_analysis_seed_run_resolves_restart(tmp_path):
    ex = _script("exit_analysis")
    _pre_run(tmp_path, "ft_Lr_s1", 1e-4, mark="DIVERGED")
    _pre_run(tmp_path, "ft_Lr_s1_lr2", 5e-5)
    assert ex._seed_run(tmp_path / "runs" / "ft_Lr_s0", 1) == tmp_path / "runs" / "ft_Lr_s1_lr2"
    assert ex._seed_run(tmp_path / "runs" / "ft_Lr_s0", 2) == tmp_path / "runs" / "ft_Lr_s2"


# ---------------------------------------------------------------- tokenizer file (T11)

@pytest.mark.parametrize("name,argv", [
    ("evaluate", ["--run", "{tmp}/run", "--split", "val", "--data", "{tmp}/corpus"]),
    ("generate", ["--run", "{tmp}/run", "--prompts", "{tmp}/val_prompts.npz", "--out", "{tmp}/gen/G8"]),
    ("make_prompts", ["--split", "val", "--data", "{tmp}/corpus", "--out", "{tmp}/prompts"]),
    ("exit_analysis", ["--run", "{tmp}/run", "--split", "val", "--calibrate", "--data", "{tmp}/corpus"]),
    ("music_metrics", ["--gen", "{tmp}/gen/G8", "--real", "{tmp}/val_prompts.npz", "--out", "{tmp}/metrics"]),
    ("adaptive_decode", ["--run", "{tmp}/run", "--data", "{tmp}/corpus"]),
])
def test_scripts_refuse_missing_tokenizer(name, argv, tmp_path, monkeypatch):
    """A missing --tokenizer is an error, never a silently rebuilt tokenizer; nothing is written."""
    import jazzloop.guard as guard
    from jazzloop.corpus import TokenStore

    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(guard, "RESULTS_DIR", results)
    import hashlib
    (results / "prereg.md").write_text("prereg\n")  # adaptive_decode works on test: open it
    (results / "prereg.sha256").write_text(hashlib.sha256(b"prereg\n").hexdigest() + "  prereg.md\n")
    (results / "tau.json").write_text(json.dumps({"tau_star": 1e-3}))
    ids = [np.arange(1, 400, dtype=np.uint16) % 600 for _ in range(4)]
    TokenStore.write(tmp_path / "corpus" / "pijama" / "tokens", ids,
                     pd_frame(piece_id=[0, 1, 2, 3], split=["train", "val", "val", "test"]))
    np.savez(tmp_path / "val_prompts.npz", prompts=np.ones((1, 8), np.int64), cont=np.ones((1, 8), np.int64),
             piece_id=np.arange(1), offset=np.ones(1, np.int64), split=np.array("val"))
    (tmp_path / "run").mkdir()
    mod = _script(name)
    argv = [x.format(tmp=tmp_path) for x in argv] + ["--tokenizer", str(tmp_path / "missing.json")]
    before = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*"))
    with pytest.raises(SystemExit) as e:
        mod.main(argv)
    assert "missing.json" in str(e.value.code) and "build_tokenizer.py" in str(e.value.code)
    assert sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == before


def pd_frame(**cols):
    import pandas as pd
    return pd.DataFrame(cols)
