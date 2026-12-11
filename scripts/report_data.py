"""Data reports (PLAN §10, Fase 1, paso 7): results/leakage.md and results/corpus_stats.md, in Spanish.

usage: report_data.py [--aria data/corpus/aria] [--fingerprint data/fingerprint] [--corpus data/corpus]
         [--tokenizer data/tokenizer/tsd10ms.json] [--results results]

Model-free: reads pieces.parquet and the token memmap directly. leakage.md covers the Aria leakage against
PiJAMA/JTD (files and hours flagged, score histograms, the 0.04–0.08 band of both configurations, the 20 best
matches with metadata), JTD against PiJAMA, the internal PiJAMA duplicates (pointer to split_check.md) and the
held-out deduplication (heldout_score histogram, discarded fraction per genre, the < 0.08 subset and a warning
if > 2 % of the held-out falls in [0.3, 0.5); the threshold stays at 0.5, PLAN §4.6). corpus_stats.md covers
tokens/note, notes/s, chord fraction, distributions and the P-all token total.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import jazzloop.guard as guard
from jazzloop.aria import HELDOUT_SPLITS, HIST_EDGES
from jazzloop.corpus import TokenStore
from jazzloop.fingerprint import FP_MAIN, FP_NOVOTE
from jazzloop.tokenizer import PITCH, TIME, Tok, build_tokenizer, load_tok

BAND = (0.04, 0.08)
WARN_LO, WARN_HI, WARN_FRAC = 0.3, 0.5, 0.02
ROWS_PER_CHUNK = 4096


def _n(x) -> str:
    return f"{int(x):,}".replace(",", ".")


def _f(x, d=2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def _pct(x) -> str:
    return _f(100 * x, 2) + " %"


def _hist_table(scores, edges=HIST_EDGES) -> list[str]:
    c = np.histogram(np.asarray(scores, float), bins=edges)[0]
    L = ["| score | segmentos |", "|---|---|"]
    for lo, hi, k in zip(edges[:-1], edges[1:], c):
        L.append(f"| [{_f(lo)}; {_f(hi) if np.isfinite(hi) else '∞'}) | {_n(k)} |")
    return L


def leakage_section(p: pd.DataFrame, ref_meta) -> list[str]:
    fm, fn = p["leak_main"] >= FP_MAIN["threshold"], p["leak_novote"] >= FP_NOVOTE["threshold"]
    flag = fm | fn
    L = ["## Aria contra PiJAMA y JTD", "",
         f"Segmentos de Aria con audio_score ≥ 0,9: {_n(len(p))} ({_n(p['file_id'].nunique())} archivos, "
         f"{_f(p['seconds'].sum() / 3600, 1)} h).", "",
         "| criterio | segmentos | archivos | horas |", "|---|---|---|---|"]
    for name, m in ((f"6-gramas con voto ≥ {_f(FP_MAIN['threshold'])}", fm),
                    (f"8-gramas sin voto ≥ {_f(FP_NOVOTE['threshold'])}", fn),
                    ("unión (excluida de P-all)", flag), ("sólo 8-gramas sin voto", fn & ~fm)):
        L.append(f"| {name} | {_n(m.sum())} | {_n(p.loc[m, 'file_id'].nunique())} | "
                 f"{_f(p.loc[m, 'seconds'].sum() / 3600, 1)} |")
    L += ["", f"### Banda dudosa {_f(BAND[0])}–{_f(BAND[1])}", "",
          "| configuración | segmentos en la banda | de ellos, fuera de P-all por la otra configuración |",
          "|---|---|---|"]
    for name, col, other in (("6-gramas con voto", "leak_main", fn), ("8-gramas sin voto", "leak_novote", fm)):
        b = (p[col] >= BAND[0]) & (p[col] < BAND[1])
        L.append(f"| {name} | {_n(b.sum())} | {_n((b & other).sum())} |")
    for name, col in (("6-gramas con voto", "leak_main"), ("8-gramas sin voto", "leak_novote")):
        L += ["", f"### Histograma de scores de fuga ({name})", ""] + _hist_table(p[col])
    g = p.assign(genre=p["genre"].fillna("<sin género>"), flag=flag).groupby("genre")["flag"].agg(["sum", "count"])
    g = g[g["sum"] > 0].sort_values("sum", ascending=False)
    L += ["", "### Segmentos marcados por género", "", "| género | marcados | total | fracción |", "|---|---|---|---|"]
    L += [f"| {k} | {_n(r['sum'])} | {_n(r['count'])} | {_pct(r['sum'] / r['count'])} |" for k, r in g.iterrows()]
    top = p.assign(rel=np.maximum(p["leak_main"] / FP_MAIN["threshold"], p["leak_novote"] / FP_NOVOTE["threshold"]))
    top = top[top["rel"] > 0].sort_values("rel", ascending=False).head(20)
    if ref_meta is not None:
        top = top.merge(ref_meta.rename(columns={"ref_id": "leak_ref", "piece_id": "ref_piece"}), on="leak_ref",
                        how="left")
    L += ["", "### Los 20 mejores matches", "",
          "| file_id | seg | género | intérprete | compositor | score voto | score sin voto | referencia |",
          "|---|---|---|---|---|---|---|---|"]
    for r in top.itertuples():
        ref = (f"{r.source} {r.ref_piece} ({r.transcription})" if ref_meta is not None and isinstance(
            getattr(r, "source", None), str) else str(r.leak_ref))
        L.append(f"| {r.file_id} | {r.seg} | {r.genre or ''} | {r.performer or ''} | {r.composer or ''} | "
                 f"{_f(r.leak_main, 3)} | {_f(r.leak_novote, 3)} | {ref} |")
    return L


def heldout_section(p: pd.DataFrame) -> list[str]:
    held = p["split"].isin(HELDOUT_SPLITS)
    h = p[held]
    L = ["## Deduplicación del held-out de Aria (PLAN §4.6)", ""]
    if not len(h) or h["heldout_score"].isna().all():
        return L + ["Sin held-out deduplicado (falta correr `finalize_heldout`)."]
    s = h["heldout_score"].to_numpy(float)
    L += [f"Held-out: {_n(len(h))} segmentos ({_n(h['file_id'].nunique())} archivos). `heldout_score` = score "
          "máximo (6-gramas con voto) contra Aria-train; con ≥ 0,5 es la misma grabación y pasa a `heldout_dup`.", "",
          "| split | segmentos | archivos | tokens |", "|---|---|---|---|"]
    for sp in ("heldout_dup", "aria_val", "aria_test"):
        m = h["split"] == sp
        L.append(f"| {sp} | {_n(m.sum())} | {_n(h.loc[m, 'file_id'].nunique())} | {_n(h.loc[m, 'n_tokens'].sum())} |")
    L += ["", "### Histograma de heldout_score", ""] + _hist_table(s)
    g = h.assign(genre=h["genre"].fillna("<sin género>"), dup=h["split"] == "heldout_dup").groupby("genre")["dup"]
    L += ["", "### Fracción descartada por género", "", "| género | descartados | held-out | fracción |",
          "|---|---|---|---|"]
    L += [f"| {k} | {_n(v.sum())} | {_n(len(v))} | {_pct(v.mean())} |" for k, v in g]
    nl = p["split"] == "heldout_leak"
    L.append(f"\nheldout_leak (held-out con fuga, fuera de val/test): {_n(nl.sum())} segmentos "
             f"({_n(p.loc[nl, 'file_id'].nunique())} archivos, {_n(p.loc[nl, 'n_tokens'].sum())} tokens); "
             "el held-out sale de P-all, así que estos archivos no entran en ningún split.")
    t = h[h["split"] == "aria_test"]
    lo = t["heldout_score"] < 0.08
    L += ["", f"Subconjunto de Aria-test con heldout_score < 0,08 (robustez de PRE, §8.2): {_n(lo.sum())} de "
          f"{_n(len(t))} segmentos, {_n(t.loc[lo, 'n_tokens'].sum())} de {_n(t['n_tokens'].sum())} tokens."]
    frac = float(((s >= WARN_LO) & (s < WARN_HI)).mean())
    L.append(f"\nFracción del held-out en [0,3; 0,5): {_pct(frac)}.")
    if frac > WARN_FRAC:
        L.append(f"\n**AVISO:** más del {_pct(WARN_FRAC)} del held-out cae en [0,3; 0,5), tramo que mezcla duplicados "
                 "con ruido y otras interpretaciones. El umbral se mantiene en 0,5: la mezcla la cubre la regla de "
                 "robustez con el subconjunto < 0,08 (§8.2).")
    return L


def jazz_section(corpus: Path, results: Path) -> list[str]:
    L = ["## JTD contra PiJAMA y duplicados internos de PiJAMA", ""]
    jp = corpus / "jtd" / "tokens" / "pieces.parquet"
    if jp.exists():
        j = pd.read_parquet(jp)
        m = j["jtd_train_score"] >= FP_MAIN["threshold"]
        L.append(f"JTD: {_n(len(j))} piezas; {_n(m.sum())} con match ≥ 0,08 contra PiJAMA-train (fuera de jtd_eval); "
                 f"{_n(((j['jtd_train_score'] >= BAND[0]) & ~m).sum())} en la banda 0,04–0,08.")
    else:
        L.append(f"JTD: no encontrado ({jp}).")
    sc = results / "split_check.md"
    L.append(f"\nDuplicados internos de PiJAMA: ver `{sc.name}` (agrupados por fingerprint antes del split por álbum)."
             if sc.exists() else "\nDuplicados internos de PiJAMA: `split_check.md` no encontrado.")
    return L


def token_stats(st: TokenStore, tok: Tok, rows) -> dict:
    """Pitch tokens and chord tokens (Pitch not preceded by TimeShift) over ``rows``, in memmap chunks."""
    n_pitch = n_chord = 0
    rows = np.asarray(rows)
    for i in range(0, len(rows), ROWS_PER_CHUNK):
        rr = rows[i:i + ROWS_PER_CHUNK]
        lo, hi = int(st.offsets[rr[0]]), int(st.offsets[rr[-1] + 1])
        types = tok.type_of[np.asarray(st.tokens[lo:hi], np.int64)]
        mask = np.zeros(hi - lo, dtype=bool)
        for r in rr:
            mask[st.offsets[r] - lo:st.offsets[r + 1] - lo] = True
        prev = np.concatenate([[-1], types[:-1]])
        is_p = (types == PITCH) & mask
        n_pitch += int(is_p.sum())
        n_chord += int((is_p & (prev != TIME)).sum())
    return dict(n_pitch=n_pitch, n_chord=n_chord)


def _q(a, ps=(5, 25, 50, 75, 95), d=1) -> str:
    a = np.asarray(a, float)
    return " / ".join(_f(np.percentile(a, x), d) for x in ps) if len(a) else "-"


def corpus_stats(p: pd.DataFrame, st: TokenStore, tok: Tok) -> list[str]:
    pool = p["in_pool"].astype(bool)
    L = ["# Estadísticas del corpus de Aria (PLAN §4.6–4.7)", "",
         "| conjunto | segmentos | archivos | horas | notas | tokens | tokens/nota | notas/s |",
         "|---|---|---|---|---|---|---|---|"]
    sets = [("P-all (in_pool)", pool)] + [(sp, p["split"] == sp)
                                          for sp in ("train", "heldout_leak") + HELDOUT_SPLITS[1:]]
    sets.append(("todo", pd.Series(True, index=p.index)))
    for name, m in sets:
        q = p[m]
        sec, nn, nt = q["seconds"].sum(), q["n_notes"].sum(), q["n_tokens"].sum()
        L.append(f"| {name} | {_n(len(q))} | {_n(q['file_id'].nunique())} | {_f(sec / 3600, 1)} | {_n(nn)} | "
                 f"{nt} | {_f(nt / max(1, nn), 3)} | {_f(nn / sec if sec else 0.0)} |")
    L += ["", f"Total de tokens de P-all: **{int(p.loc[pool, 'n_tokens'].sum())}** "
          "(BOS y EOS incluidos)."]
    ts = token_stats(st, tok, np.flatnonzero(pool.to_numpy())) if pool.any() else dict(n_pitch=0, n_chord=0)
    L.append(f"\nFracción de notas de P-all sin TimeShift previo (acordes en la grilla de 10 ms): "
             f"{_pct(ts['n_chord'] / max(1, ts['n_pitch']))}.")
    q = p[pool]
    nps = q["n_notes"] / q["seconds"].where(q["seconds"] > 0)
    L += ["", "## Distribuciones por segmento de P-all (p5 / p25 / p50 / p75 / p95)", "",
          "| magnitud | valores |", "|---|---|",
          f"| segundos | {_q(q['seconds'])} |", f"| notas | {_q(q['n_notes'], d=0)} |",
          f"| tokens | {_q(q['n_tokens'], d=0)} |", f"| notas/s | {_q(nps.dropna())} |",
          f"| audio_score | {_q(q['audio_score'], d=3)} |"]
    g = q.assign(genre=q["genre"].fillna("<sin género>")).groupby("genre")["n_tokens"].sum()
    g = g.sort_values(ascending=False)
    tot = max(1, int(g.sum()))
    L += ["", "## Géneros de P-all (por tokens)", "", "| género | tokens | fracción |", "|---|---|---|"]
    L += [f"| {k} | {int(v)} | {_pct(v / tot)} |" for k, v in g.items()]
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aria", default="data/corpus/aria")
    ap.add_argument("--fingerprint", default="data/fingerprint")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--results", default=None, help="default: the project's results/ (jazzloop.guard.RESULTS_DIR)")
    a = ap.parse_args(argv)
    results = Path(a.results) if a.results else guard.RESULTS_DIR
    results.mkdir(parents=True, exist_ok=True)
    tok = load_tok(a.tokenizer) if Path(a.tokenizer).exists() else Tok(build_tokenizer())
    st = TokenStore(a.aria)
    p = st.pieces
    rm = Path(a.fingerprint) / "ref_meta.parquet"
    ref_meta = pd.read_parquet(rm) if rm.exists() else None
    leak = (["# Fuga entre datasets (PLAN §4.5–4.6)", ""] + leakage_section(p, ref_meta) + [""]
            + jazz_section(Path(a.corpus), results) + [""] + heldout_section(p))
    (results / "leakage.md").write_text("\n".join(leak) + "\n")
    (results / "corpus_stats.md").write_text("\n".join(corpus_stats(p, st, tok)) + "\n")
    print(f"wrote {results / 'leakage.md'} and {results / 'corpus_stats.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
