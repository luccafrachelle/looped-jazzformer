"""Pairwise listening test (PLAN §8.5): build the material, then analyse the answers.

usage:
  listening_test.py build --prompts data/prompts/test_prompts.npz --gen-g20 results/gen/G20 --gen-l4 results/gen/L4
                          --gen-lr results/gen/Lr_rstar [--listeners 20] [--n-prompts 8] [--seed 0]
                          [--out results/listening] [--data data/corpus] [--tokenizer data/tokenizer/tsd10ms.json]
                          [--sf2 ...] [--fluidsynth ...]
  listening_test.py analyze answers/*.csv [--design results/listening/design.csv] [--out results/listening.md]
                          [--n-boot 2000] [--seed 0]

build: the prompt file's split goes through the test guard (``check_test_access``) and the pianist of each prompt
comes from ``TokenStore.ids(split)`` positions, so a test file before the preregistration exits 1. It picks
``--n-prompts`` prompts of distinct pianists (seeded), takes sample 0 of each system (Real, G20, L4, Lr@r*; Real is the
prompt file's true continuation), cuts the last 5 s of the prompt + 20 s of continuation, renders each clip
(render_audio.py, -23 LUFS) under a blind random name and writes to <out>/: clips (``*.wav``), ``design.csv``
(the answer key: listener, trial, prompt, pair_type, sys_a, sys_b, file_a, file_b), ``clips.csv`` and ``index.html``
(local page with only blind file names; it exports answers as CSV: listener, trial, pref, human).
Each listener sheet has 24 pairs: each of the 6 pair types 4 times, prompts rotated (each prompt 3 times for 8
prompts), A/B side and order random.

analyze: Bradley-Terry strengths (``choix.ilsr_pairwise(4, data, alpha=0.01)``) with a percentile bootstrap over
listeners; per pair type, the share preferring the first system of the pair with a listener-level bootstrap CI and
two-sided bootstrap p, Holm-corrected over the 6 types; writes results/listening.md with the power declared in PLAN §8.5.
"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import choix
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

SYSTEMS = ("Real", "G20", "L4", "Lr@r*")
PAIR_TYPES = list(itertools.combinations(range(len(SYSTEMS)), 2))  # 6 types, (i, j) with i < j
REPS_PER_TYPE = 4
SEED_STRIDE = 1000
TICK_MS = 10
LAST_PROMPT_S, CONT_S = 5, 20
ALPHA_BT = 0.01
N_BOOT = 2000
ALPHA = 0.05

POWER_TEXT = ("Potencia declarada de antemano (PLAN §8.5): con 10-20 oyentes x 4 juicios por tipo de par (40-80 "
              "juicios), sólo se detectan preferencias de >= 70-77 % en el primer paso de Holm y de >= 66-72 % en "
              "el último. Es difícil que G20 contra L4 a igual FLOPs llegue a eso: la escucha valida que los "
              "modelos suenen razonables y detecta diferencias grandes, no las finas. Sólo se afirman los efectos "
              "que sobreviven la corrección de Holm; el resto es descriptivo. Los fragmentos son más cortos "
              "(5 + 20 s) que en otros trabajos, así que se pierde algo de la estructura a largo plazo.")


# ---------------------------------------------------------------- design

def design_sheet(rng: np.random.Generator, n_prompts: int = 8) -> list[dict]:
    """One listener's sheet: 6 types x 4 reps in random order. Slot n = 4k + j of type k takes the prompt
    ``perm[n % n_prompts]``, so a type never repeats a prompt (4 <= n_prompts) and each prompt appears
    >= floor(24 / n_prompts) times. A/B sides are random."""
    if n_prompts < REPS_PER_TYPE:
        raise ValueError(f"need >= {REPS_PER_TYPE} prompts, got {n_prompts}")
    perm = rng.permutation(n_prompts)
    trials = []
    for k, (i, j) in enumerate(PAIR_TYPES):
        for rep in range(REPS_PER_TYPE):
            a, b = (i, j) if rng.random() < 0.5 else (j, i)
            trials.append(dict(prompt=int(perm[(REPS_PER_TYPE * k + rep) % n_prompts]), pair_type=k, sys_a=a, sys_b=b))
    order = rng.permutation(len(trials))
    return [dict(trials[o], trial=t) for t, o in enumerate(order)]


def build_design(n_listeners: int, n_prompts: int, seed: int) -> pd.DataFrame:
    rows = []
    for lid in range(n_listeners):
        rng = np.random.default_rng(seed + SEED_STRIDE * lid)
        rows += [dict(listener=lid, **t) for t in design_sheet(rng, n_prompts)]
    return pd.DataFrame(rows)[["listener", "trial", "prompt", "pair_type", "sys_a", "sys_b"]]


# ---------------------------------------------------------------- analysis

def trials_from_answers(design: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Join answers (listener, trial, pref in A/B, optional human) with the design: adds winner/loser indices and
    ``first_wins`` (the lower-index system of the pair type beat the other)."""
    d = design.merge(answers, on=["listener", "trial"], how="inner", validate="one_to_one")
    pref = d["pref"].astype(str).str.upper().str.strip()
    if not pref.isin(["A", "B"]).all():
        raise ValueError("pref must be A or B")
    a_wins = (pref == "A").to_numpy()
    d["winner"] = np.where(a_wins, d["sys_a"], d["sys_b"])
    d["loser"] = np.where(a_wins, d["sys_b"], d["sys_a"])
    d["first_wins"] = (d["winner"] < d["loser"]).astype(float)
    if "human" in d:
        h = d["human"].astype(str).str.upper().str.strip()
        sys_h = np.where(h == "A", d["sys_a"], np.where(h == "B", d["sys_b"], -1))
        # for Real pairs: 1 if the judge took Real for the human performance
        d["real_is_human"] = np.where((d["pair_type"].isin([k for k, p in enumerate(PAIR_TYPES) if p[0] == 0]))
                                      & (sys_h >= 0), (sys_h == 0).astype(float), np.nan)
    return d


def bt_strengths(winners, losers, n: int = len(SYSTEMS), alpha: float = ALPHA_BT) -> np.ndarray:
    """Bradley-Terry log-strengths via ``choix.ilsr_pairwise`` (regularised)."""
    data = list(zip(np.asarray(winners).tolist(), np.asarray(losers).tolist()))
    return np.asarray(choix.ilsr_pairwise(n, data, alpha=alpha))


def _listener_arrays(d: pd.DataFrame):
    codes, uniq = pd.factorize(d["listener"])
    return codes, len(uniq)


def bt_bootstrap(d: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """BT strengths and a 95 % percentile CI per system, resampling listeners with replacement."""
    codes, L = _listener_arrays(d)
    w, lo = d["winner"].to_numpy(), d["loser"].to_numpy()
    by = [np.flatnonzero(codes == g) for g in range(L)]
    rng = np.random.default_rng(seed)
    reps = np.empty((n_boot, len(SYSTEMS)))
    for b in range(n_boot):
        idx = np.concatenate([by[g] for g in rng.integers(0, L, L)])
        reps[b] = bt_strengths(w[idx], lo[idx])
    return dict(strength=bt_strengths(w, lo), lo=np.percentile(reps, 2.5, axis=0), hi=np.percentile(reps, 97.5, axis=0))


def holm(p) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def share_ci(value: np.ndarray, listeners, n_boot: int = N_BOOT, seed: int = 0, null: float = 0.5) -> dict:
    """Mean of ``value`` (0/1 judgements) with a 95 % percentile CI and a two-sided p against ``null``, both from a
    bootstrap over listeners (a listener's judgements move together, so they are not independent)."""
    value = np.asarray(value, dtype=float)
    ok = ~np.isnan(value)
    value, listeners = value[ok], np.asarray(listeners)[ok]
    codes, L = pd.factorize(listeners)[0], len(set(listeners.tolist()))
    s = np.bincount(codes, weights=value, minlength=L)
    c = np.bincount(codes, minlength=L).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, L, (n_boot, L))
    reps = s[pick].sum(1) / c[pick].sum(1)
    p = 2 * min(np.mean(reps <= null), np.mean(reps >= null))
    return dict(share=float(s.sum() / c.sum()), lo=float(np.percentile(reps, 2.5)), hi=float(np.percentile(reps, 97.5)),
                p=float(min(1.0, max(p, 1.0 / (n_boot + 1)))), n=int(len(value)), n_listeners=int(L))


def pair_type_table(d: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    rows = []
    for k, (i, j) in enumerate(PAIR_TYPES):
        s = d[d["pair_type"] == k]
        r = share_ci(s["first_wins"].to_numpy(), s["listener"].to_numpy(), n_boot, seed + k)
        rows.append(dict(pair=f"{SYSTEMS[i]} vs {SYSTEMS[j]}", first=SYSTEMS[i], **r))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"].to_numpy())
    t["significant"] = t["p_holm"] < ALPHA
    return t


def human_table(d: pd.DataFrame, n_boot: int = N_BOOT, seed: int = 0) -> pd.DataFrame:
    rows = []
    if "real_is_human" not in d:
        return pd.DataFrame(rows)
    for k, (i, j) in enumerate(PAIR_TYPES):
        if i != 0:
            continue
        s = d[(d["pair_type"] == k) & d["real_is_human"].notna()]
        if len(s):
            rows.append(dict(pair=f"{SYSTEMS[i]} vs {SYSTEMS[j]}",
                             **share_ci(s["real_is_human"].to_numpy(), s["listener"].to_numpy(), n_boot, seed + k)))
    return pd.DataFrame(rows)


def _fmt_table(t: pd.DataFrame, cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in t.itertuples(index=False):
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def analyze(answer_files: list[str], design_path: str, out: str, n_boot: int = N_BOOT, seed: int = 0) -> int:
    design = pd.read_csv(design_path)
    answers = pd.concat([pd.read_csv(f) for f in answer_files], ignore_index=True)
    d = trials_from_answers(design, answers)
    bt = bt_bootstrap(d, n_boot, seed)
    pt = pair_type_table(d, n_boot, seed)
    ht = human_table(d, n_boot, seed)
    n_l = d["listener"].nunique()
    lines = ["# Prueba de escucha (PLAN §8.5)", "",
             f"{n_l} oyentes, {len(d)} juicios; bootstrap sobre oyentes ({n_boot} réplicas, semilla {seed}).", "",
             f"## Fuerzas de Bradley-Terry (`choix.ilsr_pairwise`, alpha={ALPHA_BT}; log-fuerzas, IC 95 %)", "",
             _fmt_table(pd.DataFrame(dict(system=SYSTEMS, strength=bt["strength"], lo=bt["lo"], hi=bt["hi"])),
                        ["system", "strength", "lo", "hi"]), "",
             "## Preferencia por tipo de par (proporción que prefiere el primer sistema)", "",
             _fmt_table(pt[["pair", "share", "lo", "hi", "n", "n_listeners", "p", "p_holm", "significant"]],
                        ["pair", "share", "lo", "hi", "n", "n_listeners", "p", "p_holm", "significant"]), "",
             "IC 95 % percentil y p bilateral (H0: 0,5) por bootstrap sobre oyentes; p_holm: corrección de Holm "
             "sobre los 6 tipos. Sólo se afirman los efectos con `significant = True`; el resto es descriptivo.", ""]
    if len(ht):
        lines += ["## Pares con Real: proporción que juzga a Real como tocado por una persona", "",
                  _fmt_table(ht[["pair", "share", "lo", "hi", "n", "n_listeners", "p"]],
                             ["pair", "share", "lo", "hi", "n", "n_listeners", "p"]), "",
                  "Descriptivo (sin corrección).", ""]
    lines += ["## Potencia", "", POWER_TEXT, ""]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines))
    print(f"listening_test: {n_l} listeners, {len(d)} judgements -> {out}")
    return 0


# ---------------------------------------------------------------- build

def make_fragment(prompt_ids, cont_notes, tok) -> np.ndarray:
    """Last LAST_PROMPT_S s of the prompt + CONT_S s of ``cont_notes`` (QNOTE, onsets relative to the prompt end)
    as one QNOTE array starting at 0. Prompt notes are those with onset in the final window; continuation notes are
    cut at CONT_S (a note running past the cut is shortened)."""
    from jazzloop.notes import QNOTE_DTYPE
    from jazzloop.tokenizer import TIME
    ids = np.asarray(prompt_ids).astype(np.int64)
    t_end = int(tok.ticks_of[ids[tok.type_of[ids] == TIME]].sum())
    pre, _, _, _ = tok.decode_split(ids, len(ids))
    win, cont_len = LAST_PROMPT_S * 1000 // TICK_MS, CONT_S * 1000 // TICK_MS
    start = max(t_end - win, 0)
    pre = pre[pre["onset"] >= start].copy()
    pre["onset"] = pre["onset"] - start
    shift = t_end - start
    post = cont_notes[cont_notes["onset"] < cont_len].copy()
    post["dur"] = np.minimum(post["dur"], cont_len - post["onset"])
    post["onset"] = post["onset"] + shift
    out = np.concatenate([pre.astype(QNOTE_DTYPE), post.astype(QNOTE_DTYPE)])
    return out[np.lexsort((out["pitch"], out["onset"]))]


def pick_prompts(artists, available, n: int, seed: int) -> list[int]:
    """n prompt indices (sorted) from ``available`` with pairwise distinct artists, chosen with ``default_rng(seed)``."""
    rng = np.random.default_rng(seed)
    chosen, seen = [], set()
    for i in rng.permutation(sorted(available)).tolist():
        if artists[i] not in seen:
            seen.add(artists[i])
            chosen.append(int(i))
        if len(chosen) == n:
            return sorted(chosen)
    raise ValueError(f"only {len(chosen)} prompts of distinct pianists available, need {n}")


def _html(trials_by_listener: dict, n_trials: int) -> str:
    data = json.dumps(trials_by_listener)
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Prueba de escucha</title></head><body>
<h1>Prueba de escucha</h1>
<p>Escuchá los dos fragmentos (A y B) y contestá. Sin tiempo límite; podés volver a escuchar.</p>
<div id="start">Número de oyente: <input id="lid" type="number" min="0"> <button onclick="begin()">Empezar</button></div>
<div id="trial" style="display:none">
<h2 id="head"></h2>
<p>A: <audio id="a" controls></audio></p><p>B: <audio id="b" controls></audio></p>
<p>¿Cuál preferís como continuación musical?
<label><input type="radio" name="pref" value="A"> A</label> <label><input type="radio" name="pref" value="B"> B</label></p>
<p id="hq" style="display:none">¿Cuál te parece tocado por una persona?
<label><input type="radio" name="human" value="A"> A</label> <label><input type="radio" name="human" value="B"> B</label></p>
<button onclick="next()">Siguiente</button></div>
<div id="end" style="display:none"><p>Listo. Descargá tus respuestas y enviálas.</p>
<button onclick="save()">Descargar CSV</button></div>
<script>
const SHEETS = {data}, N = {n_trials};
let sheet, t = 0, lid, answers = [];
function q(n) {{ const r = document.querySelector('input[name=' + n + ']:checked'); return r ? r.value : ''; }}
function begin() {{ lid = document.getElementById('lid').value; sheet = SHEETS[lid];
  if (!sheet) {{ alert('Número de oyente inválido'); return; }}
  document.getElementById('start').style.display = 'none'; show(); }}
function show() {{ const tr = sheet[t];
  document.getElementById('trial').style.display = ''; document.getElementById('head').textContent = 'Par ' + (t + 1) + ' de ' + N;
  document.getElementById('a').src = tr.file_a; document.getElementById('b').src = tr.file_b;
  document.getElementById('hq').style.display = tr.real ? '' : 'none';
  document.querySelectorAll('input[type=radio]').forEach(r => r.checked = false); }}
function next() {{ const tr = sheet[t], pref = q('pref'), human = tr.real ? q('human') : '';
  if (!pref || (tr.real && !human)) {{ alert('Contestá todas las preguntas'); return; }}
  answers.push([lid, tr.trial, pref, human]); t++;
  if (t < N) show(); else {{ document.getElementById('trial').style.display = 'none'; document.getElementById('end').style.display = ''; }} }}
function save() {{ const csv = 'listener,trial,pref,human\\n' + answers.map(r => r.join(',')).join('\\n') + '\\n';
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], {{type: 'text/csv'}}));
  a.download = 'answers_' + lid + '.csv'; a.click(); }}
</script></body></html>
"""


def build(a) -> int:
    from jazzloop.corpus import TokenStore
    from jazzloop.guard import check_test_access
    from jazzloop.midi_io import write_midi
    from jazzloop.tokenizer import Tok, build_tokenizer, load_tok
    import render_audio

    z = np.load(a.prompts)
    split = str(z["split"])
    try:
        check_test_access(split)
        store = TokenStore(Path(a.data) / "pijama" / "tokens")
        store.ids(split)  # the corpus guard; model_free is never passed
    except PermissionError as e:
        print(f"listening_test: {e}", file=sys.stderr)
        return 1
    tok = load_tok(a.tokenizer) if Path(a.tokenizer).exists() else Tok(build_tokenizer())
    gens = {"G20": Path(a.gen_g20), "L4": Path(a.gen_l4), "Lr@r*": Path(a.gen_lr)}
    avail = set(range(len(z["prompts"])))
    for g in gens.values():
        avail &= {int(p.stem[1:4]) for p in g.glob("p[0-9][0-9][0-9]_s0.mid")}
    pieces = store.pieces
    col = "artist" if "artist" in pieces else "group"
    artists = {i: str(pieces[col].iloc[int(pid)]) for i, pid in enumerate(z["piece_id"])}
    chosen = pick_prompts(artists, avail, a.n_prompts, a.seed)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    seam = z["prompts"].shape[1]
    clips, tmp = {}, out / "_tmp"
    tmp.mkdir(exist_ok=True)
    for slot, p in enumerate(chosen):
        prompt = z["prompts"][p].astype(np.int64)
        _, real, _, _ = tok.decode_split(np.concatenate([prompt, z["cont"][p].astype(np.int64)]), seam)
        conts = {"Real": real}
        for name, g in gens.items():
            conts[name] = _read_cont(g / f"p{p:03d}_s0.mid")
        for si, name in enumerate(SYSTEMS):
            frag = make_fragment(prompt, conts[name], tok)
            code = f"{int(rng.integers(0, 16 ** 6)):06x}"
            fname = f"clip_{slot}_{code}.wav"
            write_midi(frag, tmp / "f.mid")
            render_audio.render(tmp / "f.mid", out / fname, a.fluidsynth, a.sf2)
            clips[(slot, si)] = fname
    (tmp / "f.mid").unlink(missing_ok=True)
    tmp.rmdir()

    design = build_design(a.listeners, len(chosen), a.seed)
    design["file_a"] = [clips[(p, s)] for p, s in zip(design["prompt"], design["sys_a"])]
    design["file_b"] = [clips[(p, s)] for p, s in zip(design["prompt"], design["sys_b"])]
    design["prompt_index"] = [chosen[p] for p in design["prompt"]]
    design["pianist"] = [artists[i] for i in design["prompt_index"]]
    design["sys_a_name"] = [SYSTEMS[s] for s in design["sys_a"]]
    design["sys_b_name"] = [SYSTEMS[s] for s in design["sys_b"]]
    design.to_csv(out / "design.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame([dict(prompt=s, system=SYSTEMS[si], prompt_index=chosen[s], file=f, pianist=artists[chosen[s]])
                  for (s, si), f in clips.items()]).to_csv(out / "clips.csv", index=False)
    sheets = {str(l): [dict(trial=int(r.trial), file_a=r.file_a, file_b=r.file_b, real=bool(0 in (r.sys_a, r.sys_b)))
                       for r in g.itertuples()] for l, g in design.groupby("listener")}
    (out / "index.html").write_text(_html(sheets, len(next(iter(sheets.values())))))
    print(f"listening_test: {len(clips)} clips, {a.listeners} sheets -> {out}")
    return 0


def _read_cont(path):
    from jazzloop.midi_io import read_midi
    from jazzloop.notes import quantize
    return quantize(read_midi(path, fold_pedal=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--prompts", required=True)
    b.add_argument("--gen-g20", required=True)
    b.add_argument("--gen-l4", required=True)
    b.add_argument("--gen-lr", required=True)
    b.add_argument("--listeners", type=int, default=20)
    b.add_argument("--n-prompts", type=int, default=8)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="results/listening")
    b.add_argument("--data", default="data/corpus")
    b.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    b.add_argument("--sf2", default=None)
    b.add_argument("--fluidsynth", default=None)
    an = sub.add_parser("analyze")
    an.add_argument("answers", nargs="+")
    an.add_argument("--design", default="results/listening/design.csv")
    an.add_argument("--out", default="results/listening.md")
    an.add_argument("--n-boot", type=int, default=N_BOOT)
    an.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "analyze":
        return analyze(a.answers, a.design, a.out, a.n_boot, a.seed)
    import render_audio
    a.sf2 = a.sf2 or str(render_audio.SF2)
    a.fluidsynth = a.fluidsynth or str(render_audio.FLUIDSYNTH)
    for what, p in (("FluidSynth binary", a.fluidsynth), ("SoundFont", a.sf2)):
        if not Path(p).is_file():
            print(f"listening_test: {what} not found: {p} (see PLAN §13)", file=sys.stderr)
            return 1
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
