"""Write the preregistration (PLAN §8.2): results/prereg.md + results/prereg.sha256, and results/test_runs.txt.

usage: prereg.py [--plan PLAN.md]

Refuses (exit 1, writes nothing) unless:
- results/prereg.md does not exist yet (test runs once);
- ``git status --porcelain --untracked-files=all -- results configs src scripts`` is empty (choices and code
  committed; data/, runs/ and the queues/ logs stay out);
- results/h5_mode.json is tracked, its git history has exactly one commit, that commit is an ancestor of (or
  equal to) the ``env.git`` commit recorded in every non-smoke runs/*/config.yaml (runs/smoke_* excluded; a missing
  or unknown env.git refuses), and its ``hcdf_validation_sha256`` matches results/hcdf_validation.json
  (PLAN §16, critique N10: the H5 label is fixed in Phase 1, without models);
- every input exists with its P25 keys: lr_choice, recurrence_check (plan B, if any, already passed),
  recurrence_pre (L4 and Lr), h5_mode, ft_choice and scr_choice (the 4 arms each, and each chosen
  configs/<run>.yaml exists), tau, rstar and hcdf_validation;
- every run going to test (PRE: 5; FT: 4 arms x 3 seeds + G8-s1; SCR: the chosen ones and their seeds; SCR-32:
  L4 and G20 x 3 seeds, PLAN §7.5 amendment), resolved
  with ``jazzloop.runs.resolve_run`` (P27), has DONE, a config.yaml and a checkpoint (best.pt, else final.pt).

prereg.md (Spanish) holds the git commit (HEAD), the runs with the sha256 of their config.yaml and checkpoint,
the val choices and the sha256 of their configs/<run>.yaml, τ* and r*, the recurrence rules and results with the
interpretation flags (and the plan-B confound if it was used), the H5 label with the HCDF validation history and
the implementation differences against the critic's reference, ``H5_ANALYSIS_CHOICES``, the numeric thresholds,
and a verbatim copy of PLAN §3, §7.5, §7.6, §8.1–§8.3 and the §11 recurrence and HCDF rows. prereg.sha256 is in
sha256sum format (P10): ``<hex>  prereg.md``. Commit results/prereg.md, prereg.sha256 and test_runs.txt next.

results/ is ``jazzloop.guard.RESULTS_DIR``; the project root (git work tree, runs/) is its parent.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

from jazzloop import ROOT, guard, stats
from jazzloop.exit_analysis import H5_ANALYSIS_CHOICES
from jazzloop.runs import resolve_run

ARMS = ("G8", "L4", "G20", "Lr")
SEED_ARMS_SCR = ("G20", "L4")
CLEAN_PATHS = ("results", "configs", "src", "scripts")
INPUTS = ("lr_choice.json", "recurrence_check.json", "recurrence_pre.json", "h5_mode.json", "ft_choice.json",
          "scr_choice.json", "tau.json", "rstar.json", "hcdf_validation.json")
PRE_SPLITS, JAZZ_SPLITS = "aria_test", "test,jtd_eval"

HCDF_HISTORY = (
    "- Criterio original (v2): en JTD, tasa de picos de HCDF a ±150 ms de un downbeat ≥ 1,2× la tasa fuera de "
    "esas ventanas. Medido por el crítico en las 1.294 piezas, sin modelos: **1,028** (falló; ninguna variante "
    "llegó a 1,2).\n"
    "- El criterio nuevo (contraste contra clases de altura al azar con el mismo ritmo; pasa si la cota inferior "
    "del IC 95 % por pianistas es > 0) se fijó **conociendo** el número del crítico: **+0,076 [0,054; 0,100]** "
    "(`notes/research/scripts_critic/hcdf_jtd_paired.py`). La medición no usa modelos, así que no toca ninguna "
    "comparación entre brazos.\n")
HCDF_DIFFS = (
    "Diferencias de implementación de `validate_hcdf.py` respecto de la referencia del crítico "
    "(`notes/research/scripts_critic/hcdf_jtd_paired.py`):\n"
    "- la entrada son las notas del proyecto, cuantizadas a 10 ms por `clean()` y desplazadas por `t0` "
    "(no el MIDI crudo);\n"
    "- piso entero exacto para el frame de 50 ms (la referencia usa un piso en coma flotante);\n"
    "- 20 realizaciones con clases de altura al azar y 10.000 remuestreos (la referencia: 1 y 2.000);\n"
    "- `min_notes` se cuenta después de `clean()`.\n")
DROPOUT_NOTE = (
    "Dropout (FT y SCR): sólo en las salidas de las ramas residuales (atención y MLP) de cada bloque; no hay "
    "dropout sobre las probabilidades de atención ni sobre el embedding.\n")


class Refuse(Exception):
    pass


def _git(root: Path, *args) -> str:
    p = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if p.returncode != 0:
        raise Refuse(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_clean(root: Path) -> None:
    out = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *CLEAN_PATHS)
    if out.strip():
        raise Refuse("uncommitted changes in results/ configs/ src/ scripts/ (commit them first):\n" + out.rstrip())


def real_run_configs(runs: Path) -> list[Path]:
    """Every runs/*/config.yaml outside runs/smoke_* (symlinked selections included)."""
    if not runs.is_dir():
        return []
    return sorted(d / "config.yaml" for d in runs.iterdir()
                  if d.is_dir() and not d.name.startswith("smoke_") and (d / "config.yaml").is_file())


def _is_ancestor(root: Path, a: str, b: str) -> bool | None:
    """True/False for ``a`` ancestor of (or equal to) ``b``; None if ``b`` is not a commit of this repository."""
    if subprocess.run(["git", "cat-file", "-e", f"{b}^{{commit}}"], cwd=root, capture_output=True).returncode != 0:
        return None
    return subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=root, capture_output=True).returncode == 0


def check_h5_mode(root: Path, results: Path, runs: Path) -> dict:
    """The H5 label rules (PLAN §16, N10). Returns h5_mode.json with its commit and commit time.

    Ordering uses commit ancestry, not file times: every non-smoke run records ``env.git`` (HEAD when it
    started) in its config.yaml, and the h5_mode.json commit must be an ancestor of (or equal to) it."""
    f = results / "h5_mode.json"
    rel = f.relative_to(root).as_posix()
    if not f.is_file():
        raise Refuse(f"{rel} is missing (scripts/set_h5_mode.py at the end of Phase 1)")
    if not _git(root, "ls-files", "--", rel).strip():
        raise Refuse(f"{rel} is not committed")
    log = [ln.split() for ln in _git(root, "log", "--format=%H %ct", "--", rel).splitlines() if ln.strip()]
    if len(log) != 1:
        raise Refuse(f"{rel} has {len(log)} commits in git history; the H5 label is fixed in a single commit")
    commit, ts = log[0][0], int(log[0][1])
    bad = []
    for cfg in real_run_configs(runs):
        try:
            doc = yaml.safe_load(cfg.read_text())
        except yaml.YAMLError:
            doc = None
        env = doc.get("env") if isinstance(doc, dict) else None
        sha = env.get("git") if isinstance(env, dict) else None
        sha = sha if isinstance(sha, str) else None
        where = cfg.relative_to(root).as_posix()
        if not sha:
            bad.append(f"{where}: no env.git")
            continue
        anc = _is_ancestor(root, commit, str(sha))
        if anc is None:
            bad.append(f"{where}: env.git {sha} unknown to the repository")
        elif not anc:
            bad.append(f"{where}: started at {sha}, which does not contain the {rel} commit {commit[:12]}")
    if bad:
        raise Refuse(f"{rel} must be committed before every non-smoke run:\n  " + "\n  ".join(bad))
    h5 = json.loads(f.read_text())
    val = results / "hcdf_validation.json"
    if not val.is_file() or h5.get("hcdf_validation_sha256") != _sha(val):
        raise Refuse("results/hcdf_validation.json does not match the sha256 recorded in results/h5_mode.json")
    return {**h5, "commit": commit, "commit_time": datetime.fromtimestamp(ts).astimezone().isoformat()}


CHOICE_KEYS = ("run", "lr", "dropout", "branch_epoch", "val_bpn", "tokens_seen")
SCHEMA = {  # P25: top-level keys, and per-arm keys where the file is keyed by arm
    "lr_choice": (("G8", "G20", "L4", "Lr", "plan"), None),
    "recurrence_check": (("plan", "passes", "recurrence_ignored", "core_norm", "adapter_init", "arms"), None),
    "recurrence_pre": (("L4", "Lr"), ("bpn_r1", "bpn_r4", "rel_gap", "ignored")),
    "h5_mode": (("mode", "date", "hcdf_validation_sha256"), None),
    "ft_choice": (ARMS, CHOICE_KEYS),
    "scr_choice": (ARMS, CHOICE_KEYS),
    "tau": (("tau_star", "target_mean", "mean_depth", "by_type", "huginn"), None),
    "rstar": (("rstar",), None),
    "hcdf_validation": (("passes",), None),
}


def load_inputs(results: Path) -> dict:
    """The 9 input jsons, checked against the P25 keys (Refuse on a missing file or key)."""
    missing = [n for n in INPUTS if not (results / n).is_file()]
    if missing:
        raise Refuse(f"missing inputs in results/: {', '.join(missing)}")
    inp, errs = {}, []
    for n in INPUTS:
        try:
            inp[n[:-5]] = json.loads((results / n).read_text())
        except json.JSONDecodeError as e:
            errs.append(f"{n}: not valid JSON ({e})")
    if errs:
        raise Refuse("; ".join(errs))
    for name, (top, per_arm) in SCHEMA.items():
        d = inp[name]
        errs += [f"{name}.json: no {k!r}" for k in top if not isinstance(d, dict) or k not in d]
        if per_arm and isinstance(d, dict):
            errs += [f"{name}.json: {arm} is not an object" for arm in top if arm in d and not isinstance(d[arm], dict)]
            errs += [f"{name}.json: {arm} has no {k!r}" for arm in top if isinstance(d.get(arm), dict)
                     for k in per_arm if k not in d[arm]]
    if errs:
        raise Refuse("inputs do not follow the P25 schemas: " + "; ".join(errs))
    return inp


def chosen_configs(root: Path, inp: dict) -> dict[str, str]:
    """sha256 of configs/<run>.yaml of every chosen FT/SCR grid run (Refuse if one is missing)."""
    out, bad = {}, []
    for reg in ("ft_choice", "scr_choice"):
        for arm in ARMS:
            p = root / "configs" / f"{inp[reg][arm]['run']}.yaml"
            if p.is_file():
                out[p.relative_to(root).as_posix()] = _sha(p)
            else:
                bad.append(p.relative_to(root).as_posix())
    if bad:
        raise Refuse("chosen configs missing: " + ", ".join(bad))
    return out


def runs_for_test(inp: dict) -> list[tuple[str, str, str]]:
    """(regime, base run name, splits) of every run that goes to test (PLAN §10, Phase 6)."""
    out = [("pre", f"pre_{a}", PRE_SPLITS) for a in ARMS] + [("pre", "pre_G8s1", PRE_SPLITS)]
    out += [("ft", f"ft_{a}_s{s}", JAZZ_SPLITS) for a in ARMS for s in (0, 1, 2)]
    out += [("ft", "ft_G8s1", JAZZ_SPLITS)]
    out += [("scr", f"scr_{a}_s0", JAZZ_SPLITS) for a in ARMS]
    out += [("scr", f"scr_{a}_s{s}", JAZZ_SPLITS) for a in SEED_ARMS_SCR for s in (1, 2)]
    out += [("scr32", f"scr32_{a}_s{s}", JAZZ_SPLITS) for a in SEED_ARMS_SCR for s in (0, 1, 2)]
    return out


def describe_runs(root: Path, runs: Path, names) -> list[dict]:
    rows, bad = [], []
    for regime, name, splits in names:
        d = resolve_run(name, runs)
        ck = next((d / c for c in ("best.pt", "final.pt") if (d / c).is_file()), None)
        if not (d / "DONE").is_file() or not (d / "config.yaml").is_file() or ck is None:
            bad.append(d.relative_to(root).as_posix())
            continue
        rows.append(dict(regime=regime, name=name, dir=d.relative_to(root).as_posix(),
                         target=os.path.relpath(os.path.realpath(d), root), splits=splits,
                         config_sha256=_sha(d / "config.yaml"), ckpt=ck.name, ckpt_sha256=_sha(ck)))
    if bad:
        raise Refuse("runs going to test without DONE, config.yaml or checkpoint: " + ", ".join(bad))
    return rows


def plan_sections(plan: str) -> str:
    """Verbatim PLAN §3, §7.5, §7.6, §8.1, §8.2, §8.3 and the §11 rows on recurrence and HCDF."""
    lines = plan.splitlines()

    def block(prefix: str) -> str:
        start = next(i for i, ln in enumerate(lines) if ln.startswith(prefix))
        level = len(prefix.split()[0])
        end = next((j for j in range(start + 1, len(lines))
                    if lines[j].startswith("#") and len(lines[j].split()[0]) <= level), len(lines))
        return "\n".join(lines[start:end]).rstrip("-\n ") + "\n"

    parts = [block("## 3."), block("### 7.5"), block("### 7.6"), block("### 8.1"), block("### 8.2"), block("### 8.3")]
    rows = [ln for ln in lines if ln.startswith("| El looped ignora la recurrencia") or
            ln.startswith("| HCDF no mide")]
    parts.append("### §11 (filas de recurrencia y HCDF)\n\n| Riesgo | Señal | Acción |\n|---|---|---|\n" +
                 "\n".join(rows) + "\n")
    return "\n".join(parts)


def _json_block(obj) -> str:
    return "```json\n" + json.dumps(obj, indent=2, ensure_ascii=False) + "\n```\n"


def thresholds() -> dict:
    return {
        "bootstrap": {"n_boot": stats.N_BOOT, "seed": stats.BOOT_SEED, "ci": "95 % percentil",
                      "grupos": "álbum (PiJAMA), archivo (Aria), pianista (JTD); por pieza como secundario"},
        "rho_text_band": list(stats.RHO_TEXT), "rho_min_gap_se": stats.RHO_MIN_GAP_SE,
        "h4": {"rs": list(stats.H4_RS), "flat_range": list(stats.H4_FLAT_RANGE), "rel_tol": stats.H4_REL_TOL,
               "r_min": "r de menor bpn en {1,2,3,4,5,6,8,12} ∪ {r*}, r ≤ 12"},
        "rstar": {"tol": stats.RSTAR_TOL, "r_cap": stats.R_CAP},
        "recurrence_rel": stats.RECUR_REL, "aria_subset_heldout_score_lt": stats.HELDOUT_SUBSET_MAX,
        "pre_noise": "|bpn(G8-FT) − bpn(G8s1-FT)| > |Δ afirmado| / 2 → no robusta al ruido de PRE",
        "h3": "IC 95 % por álbum de Δ_SCR − Δ_FT < 0 y signo negativo en las 9 combinaciones (s, s′); decide "
              "SCR-32 (enmienda de §7.5) y se reporta siempre al lado el mismo criterio con SCR a 16 épocas",
        "h5": {"min_coef": 0.05, "p_wcb_lt": 0.05, "p_perm_le": 0.05, "n_wcb": 9999, "n_placebo": 99},
    }


def render(root: Path, inp: dict, h5: dict, run_rows: list[dict], plan_path: Path, head: str) -> str:
    flags = stats.interpretation_flags(inp["recurrence_check"], inp["recurrence_pre"])
    rc = inp["recurrence_check"]
    plan_b = rc.get("plan") == "B" and bool(rc.get("passes"))
    cfg_hashes = chosen_configs(root, inp)
    for r in run_rows:
        p = root / "configs" / f"{Path(r['dir']).name}.yaml"
        if p.is_file():
            cfg_hashes[f"configs/{p.name}"] = _sha(p)
    out = [
        "# Preregistro — jazz-looped\n",
        f"- Fecha: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Commit del código (HEAD): `{head}`; `results/`, `configs/`, `src/` y `scripts/` sin cambios "
        "sin commitear.",
        f"- PLAN.md: sha256 `{_sha(plan_path)}`.",
        "- Test se corre **una sola vez**, después de commitear este archivo y `prereg.sha256`. La guardia de la "
        "capa de datos abre los splits de test sólo si el sha256 de este archivo coincide con `prereg.sha256`.\n",
        "## 1. Corridas que se evalúan en test\n",
        "PRE: los 5 modelos en Aria-test. FT: 4 brazos × 3 semillas + G8-s1; SCR: las corridas elegidas y sus "
        "semillas; SCR-32: L4 y G20 × 3 semillas (enmienda de §7.5); todas en PiJAMA-test (el test con título disjunto sale de las mismas filas) y JTD. Barrido de r "
        "en test: Lr-FT (3 semillas) con r ∈ {1, 2, 3, 4, 5, 6, 8, 12, 16, 24} ∪ {r*}; L4-FT s0 con "
        "r ∈ {2, 3, 4, 5, 6, 8}. Los reinicios con media LR (`_lr2`) reemplazan a la corrida divergida (P27).\n",
        "| Régimen | Corrida | Directorio | Destino real | Splits | sha256 config.yaml | Checkpoint | sha256 checkpoint |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r['regime']} | {r['name']} | `{r['dir']}` | `{r['target']}` | {r['splits']} | `{r['config_sha256']}` | "
          f"{r['ckpt']} | `{r['ckpt_sha256']}` |" for r in run_rows],
        "",
        "## 2. Elecciones en val\n",
        "### lr_choice.json\n", _json_block(inp["lr_choice"]),
        "### ft_choice.json\n", _json_block(inp["ft_choice"]),
        "### scr_choice.json\n", _json_block(inp["scr_choice"]),
        "### sha256 de los configs elegidos\n", _json_block(cfg_hashes),
        "## 3. τ* y r*\n",
        "### tau.json\n", _json_block(inp["tau"]),
        "### rstar.json\n", _json_block(inp["rstar"]),
        "## 4. Recurrencia (PLAN §7.6 y §11)\n",
        "Criterio: bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4), en L4 o Lr. Si se dispara al final del barrido con el "
        "plan B ya usado (`plan: \"none\"`, `recurrence_ignored`), o al final de PRE para un brazo "
        "(`recurrence_pre.json`), H1/H2 se reportan como \"el looped no usó la recurrencia\" y H4/H5 como "
        "\"no interpretables\" para ese brazo. Estas reglas se aplican solas en la agregación.\n",
        "### recurrence_check.json (fin del barrido)\n", _json_block(rc),
        "### recurrence_pre.json (fin de PRE, Aria-val)\n", _json_block(inp["recurrence_pre"]),
        "### Etiquetas de interpretación resultantes\n", _json_block(flags),
    ]
    if plan_b:
        out.append("**Se usó el plan B de §11** (receta de Huginn en el núcleo: sandwich en los bloques del núcleo y "
                   "adaptador con inicialización aleatoria, en L4 y Lr y en todas las fases). Por eso **L4 − G20 y ρ "
                   "incluyen la diferencia de normalización del núcleo** (G8 y G20 son pre-norm).\n")
    else:
        out.append(f"Plan B de §11: no se usó (`plan: {rc.get('plan')!r}`).\n")
    out += [
        "## 5. H5: etiqueta, validación de HCDF y elecciones de análisis\n",
        f"Etiqueta fijada en la Fase 1, antes de cualquier corrida que no sea de humo: **{h5.get('mode')}** "
        f"(`results/h5_mode.json`, fecha {h5.get('date')}, commit `{h5['commit']}` del {h5['commit_time']}, "
        "único commit del archivo).\n",
        _json_block({k: v for k, v in h5.items() if k not in ("commit", "commit_time")}),
        "### Historia de la validación de HCDF (PLAN §8.3)\n", HCDF_HISTORY,
        "### hcdf_validation.json (Fase 1)\n", _json_block(inp["hcdf_validation"]),
        HCDF_DIFFS,
        "### Elecciones de análisis de H5 (`H5_ANALYSIS_CHOICES`, copia literal)\n",
        _json_block(H5_ANALYSIS_CHOICES),
        "## 6. Umbrales y reglas numéricas\n",
        _json_block(thresholds()),
        DROPOUT_NOTE,
        "## 7. Texto preregistrado de PLAN.md (copia literal)\n",
        plan_sections(plan_path.read_text()),
    ]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(ROOT / "PLAN.md"))
    a = ap.parse_args(argv)
    results = Path(guard.RESULTS_DIR)
    root = results.parent
    runs = root / "runs"
    try:
        if (results / "prereg.md").exists():
            raise Refuse("results/prereg.md already exists: the preregistration is written once")
        check_clean(root)
        h5 = check_h5_mode(root, results, runs)
        inp = load_inputs(results)
        rc = inp["recurrence_check"]
        if rc.get("plan") == "B" and not rc.get("passes"):
            raise Refuse("recurrence_check.json asks for the plan-B sweep (plan B, passes false); finish it first")
        plan_path = Path(a.plan)
        if not plan_path.is_file():
            raise Refuse(f"{plan_path} not found")
        chosen_configs(root, inp)  # refuse before writing anything
        run_rows = describe_runs(root, runs, runs_for_test(inp))
        head = _git(root, "rev-parse", "HEAD").strip()
    except Refuse as e:
        print(f"prereg: {e}", file=sys.stderr)
        return 1
    text = render(root, inp, h5, run_rows, plan_path, head)
    lines = ["# run_dir  splits  (regime base_name); one line per run going to test, from results/prereg.md"]
    lines += [f"{r['dir']}  {r['splits']}  ({r['regime']} {r['name']})" for r in run_rows]
    (results / "test_runs.txt").write_text("\n".join(lines) + "\n")
    md = results / "prereg.md"
    md.write_text(text)
    (results / "prereg.sha256").write_text(f"{_sha(md)}  prereg.md\n")
    print(f"prereg: {md} ({_sha(md)}), {len(run_rows)} test runs; commit results/prereg.md results/prereg.sha256 "
          "results/test_runs.txt now")
    return 0


if __name__ == "__main__":
    sys.exit(main())
