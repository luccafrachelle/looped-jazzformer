"""Aria-MIDI: tar streaming, metadata, per-member worker (tokens + leakage scores) and the held-out split.

The tar is read with ``tarfile`` in stream mode and never extracted; MIDI bytes are parsed by symusic inside
worker processes (``process_member``). ``finalize_heldout`` deduplicates the held-out against train and splits
it into aria_val / aria_test (PLAN §4.6).
"""
import hashlib
import json
import os
import re
import tarfile
import multiprocessing as mp
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .corpus import TokenStore
from .fingerprint import FP_MAIN, FP_NOVOTE, RefIndex, grams
from .midi_io import read_midi
from .notes import NOTE_DTYPE, clean, quantize
from .tokenizer import Tok, build_tokenizer, load_tok

# Reset and re-split by finalize_heldout. "heldout_leak" (held-out file matching PiJAMA/JTD) is not among them:
# it never goes to train, aria_val, aria_test or heldout_dup.
HELDOUT_SPLITS = ("heldout", "heldout_dup", "aria_val", "aria_test")
RT_SAMPLE_MOD = 650  # ~1,000 of ~650k files: sha1(file_id) % 650 == 1
MIN_NOTES = 2
HIST_EDGES = [0.0, 0.02, 0.04, 0.08, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, np.inf]

_MEMBER_RE = re.compile(r"(?:^|/)data/[^/]{2}/([^/]+)_(\d+)\.mid$")


def iter_tar_members(path: str) -> Iterator[tuple[str, bytes]]:
    """Yield (name, bytes) of every regular file of a .tar.gz, in stream order, without touching the disk."""
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not m.isreg():
                continue
            f = tf.extractfile(m)
            yield m.name, f.read()


def parse_member_name(name: str) -> tuple[str, int] | None:
    """``[prefix/]data/<2c>/<file_id>_<seg>.mid`` -> (file_id, seg); None for anything else."""
    m = _MEMBER_RE.search(name)
    return (m.group(1), int(m.group(2))) if m else None


def load_metadata(raw: bytes) -> dict[tuple[str, int], dict]:
    """``{file_id: {"metadata": {...}, "audio_scores": {seg: score}}}`` -> {(file_id, seg): row fields}."""
    out = {}
    for fid, v in json.loads(raw).items():
        md = v.get("metadata") or {}
        for seg, score in (v.get("audio_scores") or {}).items():
            out[(str(fid), int(seg))] = dict(audio_score=float(score), genre=md.get("genre"),
                                             performer=md.get("performer"), composer=md.get("composer"))
    return out


def _hash(file_id: str) -> int:
    return int(hashlib.sha1(str(file_id).encode()).hexdigest()[:8], 16)


def is_heldout(file_id, frac: float = 0.005) -> bool:
    """Held-out by hash of file_id: every segment of a file falls together; 0.5 % ⊂ 1 %."""
    return _hash(file_id) % round(1 / frac) == 0


def in_rt_sample(file_id) -> bool:
    return _hash(file_id) % RT_SAMPLE_MOD == 1


def qnote_to_note(q) -> np.ndarray:
    """QNOTE (10 ms ticks) -> NOTE_DTYPE in ms, for the fingerprint (P12)."""
    n = np.empty(len(q), dtype=NOTE_DTYPE)
    n["onset_ms"] = np.asarray(q["onset"], np.int64) * 10
    n["dur_ms"] = np.asarray(q["dur"], np.int64) * 10
    n["pitch"], n["vel"] = q["pitch"], q["vel"]
    return n


def onset_errors_ms(n, dec) -> np.ndarray:
    """|decoded onset - original onset| (ms) per original note, against the nearest same-pitch decoded note."""
    if len(n) == 0 or len(dec) == 0:
        return np.empty(0)
    big = np.int64(1) << 40
    dk = np.sort(dec["pitch"].astype(np.int64) * big + dec["onset"].astype(np.int64) * 10)
    ok = n["pitch"].astype(np.int64) * big + n["onset_ms"].astype(np.int64)
    j = np.clip(np.searchsorted(dk, ok), 1, max(1, len(dk) - 1)) if len(dk) > 1 else np.zeros(len(ok), np.int64)
    return np.minimum(np.abs(dk[j] - ok), np.abs(dk[np.maximum(j - 1, 0)] - ok)).astype(np.float64)


def _best(idx: RefIndex, cfg: dict, n) -> tuple[float, int]:
    h, t = grams(n, n_gram=cfg["n_gram"], win_ms=cfg["win_ms"])
    hits = idx.query(h, t, vote=cfg["vote"])
    return (hits[0][1], hits[0][0]) if hits else (0.0, -1)


# ---- worker state (one copy per process, loaded by the Pool initializer) ----
_W: dict = {}


def init_worker(fp_dir, tokenizer=None, mark_dir=None) -> None:
    """Load both reference indexes and the tokenizer once per worker process.

    With ``mark_dir``, the worker keeps ``mark_dir/<pid>`` holding the member it is processing, so the parent
    can name the member a dead or hung worker was on.
    """
    _W["mark"] = None if mark_dir is None else Path(mark_dir) / str(os.getpid())
    fp_dir = Path(fp_dir)
    _W["main"] = RefIndex.load(fp_dir / "ref_main.npz")
    _W["novote"] = RefIndex.load(fp_dir / "ref_novote.npz")
    _W["tok"] = _tok(tokenizer)


def _tok(tokenizer) -> Tok:
    return Tok(build_tokenizer()) if tokenizer is None else load_tok(tokenizer)


def process_member(item) -> dict:
    """Worker: (name, file_id, seg, bytes) -> ids (BOS+body+EOS), n_notes, seconds, leak scores; or ``error``.

    ``leak_ref`` is the reference with the highest score relative to its configuration's threshold
    (-1 if neither index matches). Files in the tokenizer-validation sample also get ``rt_ok`` and
    ``onset_err_ms``. Never raises: the input is untrusted.
    """
    name, fid, seg, data = item
    mark = _W.get("mark")
    if mark is not None:
        mark.write_text(name)
    try:
        return _process(name, fid, seg, data)
    finally:
        if mark is not None:
            mark.unlink(missing_ok=True)


def _process(name, fid, seg, data) -> dict:
    out = dict(name=name, file_id=fid, seg=seg)
    try:
        tok = _W["tok"]
        n = clean(read_midi(data, fold_pedal=True))
        if len(n) < MIN_NOTES:
            return {**out, "error": f"{len(n)} notes after cleaning"}
        q = tok.snap(quantize(n))
        body = tok.encode(q)
        lm, rm = _best(_W["main"], FP_MAIN, n)
        ln, rn = _best(_W["novote"], FP_NOVOTE, n)
        ref = -1
        if rm >= 0 or rn >= 0:
            ref = rm if lm / FP_MAIN["threshold"] >= ln / FP_NOVOTE["threshold"] else rn
        out.update(ids=np.concatenate([[tok.bos], body, [tok.eos]]).astype(np.uint16), n_notes=len(n),
                   seconds=float((n["onset_ms"].astype(np.int64) + n["dur_ms"]).max()) / 1000.0,
                   leak_main=float(lm), leak_novote=float(ln), leak_ref=int(ref))
        if in_rt_sample(fid):
            dec, viol = tok.decode(body)
            out["rt_ok"] = bool(viol == 0 and np.array_equal(dec, q))
            out["onset_err_ms"] = onset_errors_ms(n, dec).astype(np.float32)
        return out
    except Exception as e:  # untrusted input: report and move on
        return {**out, "error": repr(e)}


def map_chunk(worker, items) -> list:
    """Apply ``worker`` to a chunk of members inside one worker process (build_aria's manual imap chunking)."""
    return [worker(x) for x in items]


# ---- held-out deduplication ----
_F: dict = {}


def _init_query(store_dir, index_path, tokenizer) -> None:
    _F["store"] = TokenStore(store_dir)
    _F["index"] = RefIndex.load(index_path)
    _F["tok"] = _tok(tokenizer)


def _notes_of(store: TokenStore, tok: Tok, i: int) -> np.ndarray:
    return qnote_to_note(tok.decode(store.get(int(i)))[0])


def _query_rows(rows) -> list[tuple[int, int, float]]:
    """Worker: (train row, held-out row, score) for every match of these train rows against the held-out index."""
    st, idx, tok = _F["store"], _F["index"], _F["tok"]
    out = []
    for i in rows:
        h, t = grams(_notes_of(st, tok, i), n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"])
        out += [(int(i), rid, s) for rid, s in idx.query(h, t, vote=FP_MAIN["vote"])]
    return out


def _stats(p: pd.DataFrame, split: str) -> dict:
    m = p["split"] == split
    return dict(files=int(p.loc[m, "file_id"].nunique()), rows=int(m.sum()), tokens=int(p.loc[m, "n_tokens"].sum()))


def finalize_heldout(store_dir, workers: int = 16, val_tokens: int = 2_000_000, dup_threshold: float = 0.5,
                     min_test_tokens: int = 5_000_000, tokenizer=None) -> dict:
    """Deduplicate the held-out against train and split it into aria_val / aria_test (PLAN §4.6).

    Rewrites ``split`` and ``heldout_score`` in pieces.parquet (idempotent: every held-out split is reset
    first). Returns counts per split, the duplicate fraction per genre, the ``heldout_score`` histogram and
    ``heldout_small``; when aria_test has < ``min_test_tokens`` it also writes HELDOUT_SMALL (rerun the build
    with ``--heldout-frac 0.01``). ``tokenizer``: path to the tokenizer json (None: build it in memory).
    """
    store_dir = Path(store_dir)
    st = TokenStore(store_dir)
    p = st.pieces.copy()
    tok = _tok(tokenizer)
    held = p["split"].isin(HELDOUT_SPLITS).to_numpy()
    p.loc[held, "split"] = "heldout"
    hrows = np.flatnonzero(held)
    trows = np.flatnonzero((p["split"] == "train").to_numpy())

    refs = [(int(i), *grams(_notes_of(st, tok, i), n_gram=FP_MAIN["n_gram"], win_ms=FP_MAIN["win_ms"]))
            for i in hrows]
    index_path = store_dir / "heldout_index.npz"
    RefIndex.build(refs).save(index_path)
    score = np.full(len(p), np.nan)
    score[hrows] = 0.0
    if len(hrows) and len(trows):
        chunks = [trows[k:k + 256] for k in range(0, len(trows), 256)]
        ctx = mp.get_context("spawn")
        with ctx.Pool(max(1, workers), initializer=_init_query,
                      initargs=(str(store_dir), str(index_path), tokenizer)) as pool:
            for res in pool.imap_unordered(_query_rows, chunks):
                for _, rid, s in res:
                    score[rid] = max(score[rid], s)
    index_path.unlink(missing_ok=True)
    p["heldout_score"] = score

    dup = held & (score >= dup_threshold)
    p.loc[dup, "split"] = "heldout_dup"
    keep = p[held & ~dup]
    tokens_by_file = keep.groupby("file_id")["n_tokens"].sum()
    order = sorted(tokens_by_file.index, key=lambda f: (hashlib.sha1(str(f).encode()).hexdigest(), str(f)))
    val_files, total = set(), 0
    for f in order:
        if total >= val_tokens:
            break
        val_files.add(f)
        total += int(tokens_by_file[f])
    rest = held & ~dup
    p.loc[rest, "split"] = np.where(p.loc[rest, "file_id"].isin(val_files), "aria_val", "aria_test")
    if "in_pool" in p.columns:
        p["in_pool"] = p["in_pool"].astype(bool) & (p["split"] == "train")
    p.to_parquet(store_dir / "pieces.parquet", index=False)

    hs = score[hrows]
    genre = p["genre"].fillna("<none>") if "genre" in p.columns else pd.Series("<none>", index=p.index)
    dup_by_genre = {str(g): float(dup[np.flatnonzero((genre == g).to_numpy() & held)].mean())
                    for g in sorted(genre[held].unique())}
    test = (p["split"] == "aria_test").to_numpy()
    lo = test & (score < 0.08)
    res = dict(
        counts={s: _stats(p, s) for s in ("train", "heldout_leak", "heldout_dup", "aria_val", "aria_test")},
        dup_frac_by_genre=dup_by_genre,
        hist=dict(edges=[float(e) for e in HIST_EDGES], counts=np.histogram(hs, bins=HIST_EDGES)[0].tolist()),
        frac_03_05=float(((hs >= 0.3) & (hs < 0.5)).mean()) if len(hs) else 0.0,
        test_below_008=dict(rows=int(lo.sum()), tokens=int(p.loc[lo, "n_tokens"].sum())),
        dup_threshold=dup_threshold,
    )
    res["heldout_small"] = res["counts"]["aria_test"]["tokens"] < min_test_tokens
    flag = store_dir / "HELDOUT_SMALL"
    if res["heldout_small"]:
        flag.write_text(f"aria_test has {res['counts']['aria_test']['tokens']} tokens < {min_test_tokens}: "
                        f"rerun build_aria.py with --heldout-frac 0.01\n")
    else:
        flag.unlink(missing_ok=True)
    (store_dir / "heldout_summary.json").write_text(json.dumps(res, indent=1, default=float))
    return res
