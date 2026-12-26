"""Tokenizer validation on every PiJAMA and JTD piece (PLAN §5.5). Model-free: uses ids("all", model_free=True).

usage: validate_tokenizer.py [--corpus data/corpus] [--sources pijama,jtd]
         [--tokenizer data/tokenizer/tsd10ms.json] [--report results/tokenizer_validation.md]

Checks per piece: decode(encode(snap(q))) == snap(q) exactly, 0 grammar violations, and the TokenStore row
equals BOS + encode + EOS. Onset error of every original note (ms) against its decoded note: mean <= 3.5 ms
and p95 <= 5.5 ms per source. Writes the report (in Spanish) and exits 1 if anything fails.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from jazzloop.corpus import NoteStore, TokenStore
from jazzloop.notes import quantize
from jazzloop.tokenizer import PITCH, TIME, load_tok

MAX_MEAN_ERR_MS, MAX_P95_ERR_MS = 3.5, 5.5


def onset_errors_ms(n, dec) -> np.ndarray:
    """|decoded onset - original onset| (ms) for every original note, matched to the nearest same-pitch decoded note."""
    if len(n) == 0:
        return np.empty(0)
    big = np.int64(1) << 40
    dk = np.sort(dec["pitch"].astype(np.int64) * big + dec["onset"].astype(np.int64) * 10)
    ok = n["pitch"].astype(np.int64) * big + n["onset_ms"].astype(np.int64)
    j = np.clip(np.searchsorted(dk, ok), 1, len(dk) - 1) if len(dk) > 1 else np.zeros(len(ok), np.int64)
    cand = np.stack([np.abs(dk[j] - ok), np.abs(dk[np.maximum(j - 1, 0)] - ok)])
    return cand.min(axis=0).astype(np.float64)


def check_source(src_dir: Path, tok) -> dict:
    ns, ts = NoteStore(src_dir / "notes"), TokenStore(src_dir / "tokens")
    st = dict(pieces=0, rt_fail=[], viol=0, store_fail=[], notes=0, notes_q=0, tokens=0, seconds=0.0,
              no_shift=0, errs=[], durs=[], vels=[])
    for i in ns.ids("all", model_free=True):
        n = ns.get(i)
        q = tok.snap(quantize(n))
        body = tok.encode(q)
        dec, viol = tok.decode(body)
        pid = ns.pieces["piece_id"].iloc[i]
        if not np.array_equal(dec, q):
            st["rt_fail"].append(pid)
        if not np.array_equal(ts.get(i), np.concatenate([[tok.bos], body, [tok.eos]]).astype(np.uint16)):
            st["store_fail"].append(pid)
        st["viol"] += viol
        st["pieces"] += 1
        st["notes"] += len(n)
        st["notes_q"] += len(q)
        st["tokens"] += len(body)
        st["seconds"] += float(ns.pieces["seconds"].iloc[i])
        types = tok.type_of[body.astype(np.int64)]
        prev = np.concatenate([[-1], types[:-1]])
        st["no_shift"] += int(((types == PITCH) & (prev != TIME)).sum())
        st["errs"].append(onset_errors_ms(n, dec))
        st["durs"].append(q["dur"].astype(np.int64) * 10)
        st["vels"].append(q["vel"].astype(np.int64))
    cat = lambda k: np.concatenate(st[k]) if st[k] else np.empty(0)
    st["errs"], st["durs"], st["vels"] = cat("errs"), cat("durs"), cat("vels")
    st["mean_err"] = float(st["errs"].mean()) if len(st["errs"]) else 0.0
    st["p95_err"] = float(np.percentile(st["errs"], 95)) if len(st["errs"]) else 0.0
    st["ok"] = (not st["rt_fail"] and not st["store_fail"] and st["viol"] == 0
                and st["mean_err"] <= MAX_MEAN_ERR_MS and st["p95_err"] <= MAX_P95_ERR_MS)
    return st


def _q(a, ps=(5, 25, 50, 75, 95)) -> str:
    return " / ".join(f"{np.percentile(a, p):.0f}" for p in ps) if len(a) else "-"


def render(stats: dict) -> str:
    L = ["# Validación del tokenizador (PLAN §5.5)", "",
         f"Criterios: ida y vuelta exacta, 0 violaciones de gramática, tokens del store = BOS + encode + EOS, "
         f"error de onset media ≤ {MAX_MEAN_ERR_MS} ms y p95 ≤ {MAX_P95_ERR_MS} ms.", "",
         "| fuente | piezas | notas | ida y vuelta fallidas | store distinto | violaciones | error onset media (ms) "
         "| error onset p95 (ms) | resultado |", "|---|---|---|---|---|---|---|---|---|"]
    for name, s in stats.items():
        L.append(f"| {name} | {s['pieces']} | {s['notes']} | {len(s['rt_fail'])} | {len(s['store_fail'])} | {s['viol']} "
                 f"| {s['mean_err']:.2f} | {s['p95_err']:.2f} | {'OK' if s['ok'] else 'FALLA'} |")
    L += ["", "## Estadísticas por fuente", "",
          "| fuente | tokens por nota | notas por segundo | fracción de notas sin TimeShift (acordes) "
          "| duración ms p5/p25/p50/p75/p95 | velocidad p5/p25/p50/p75/p95 |", "|---|---|---|---|---|---|"]
    for name, s in stats.items():
        tpn = s["tokens"] / max(1, s["notes_q"])
        nps = s["notes"] / s["seconds"] if s["seconds"] else 0.0
        L.append(f"| {name} | {tpn:.3f} | {nps:.2f} | {s['no_shift'] / max(1, s['notes_q']):.3f} "
                 f"| {_q(s['durs'])} | {_q(s['vels'])} |")
    for name, s in stats.items():
        for k, label in (("rt_fail", "ida y vuelta fallida"), ("store_fail", "store distinto")):
            if s[k]:
                L.append(f"\n- {name}, {label} ({len(s[k])}): {', '.join(map(str, s[k][:20]))}")
    return "\n".join(L) + "\n"


def run(sources: dict, tok, report) -> int:
    stats = {name: check_source(Path(d), tok) for name, d in sources.items()}
    report = Path(report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(stats))
    ok = all(s["ok"] for s in stats.values())
    print(f"tokenizer validation: {'OK' if ok else 'FAILED'} -> {report}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--sources", default="pijama,jtd")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--report", default="results/tokenizer_validation.md")
    a = ap.parse_args(argv)
    sources = {s: Path(a.corpus) / s for s in a.sources.split(",")}
    return run(sources, load_tok(a.tokenizer), a.report)


if __name__ == "__main__":
    sys.exit(main())
