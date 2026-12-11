"""Stream the Aria-MIDI pruned tar into the pretraining TokenStore, with leakage scores and the held-out split.

usage: build_aria.py [--tar data/raw/aria/aria-midi-v1-pruned-ext.tar.gz] [--workers 16] [--heldout-frac 0.005]
         [--out data/corpus/aria] [--fingerprint data/fingerprint] [--tokenizer data/tokenizer/tsd10ms.json]
         [--results results] [--val-tokens 2000000] [--min-test-tokens 5000000] [--min-free-gb 10]

The tar is never extracted: the main process reads it in stream mode, keeps members with audio_score >= 0.9
and hands their bytes to worker processes (symusic parsing, tokenizing, both fingerprint scores) through an
ordered ``Pool.imap``. Writes tokens.bin, offsets.npy and pieces.parquet in --out, skipped.csv (unparseable
or empty members), build_summary.json, then runs ``finalize_heldout`` and writes
<results>/tokenizer_validation_aria.json and the DONE marker. Exits 1 (no DONE) if aria_test is too small:
HELDOUT_SMALL is written and the build has to be repeated with --heldout-frac 0.01.
"""
import argparse
import json
import sys
import threading
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

import jazzloop.guard as guard
from jazzloop.aria import (finalize_heldout, init_worker, is_heldout, iter_tar_members, load_metadata,
                           parse_member_name, process_member)
from jazzloop.corpus import TokenStore, ensure_free_space
from jazzloop.fingerprint import FP_MAIN, FP_NOVOTE

MIN_AUDIO_SCORE = 0.9
CHUNKSIZE = 64
DISK_CHECK_EVERY = 10_000
MAX_MEAN_ERR_MS, MAX_P95_ERR_MS = 3.5, 5.5
COLUMNS = ["file_id", "seg", "genre", "performer", "composer", "audio_score", "n_notes", "n_tokens", "seconds",
           "leak_main", "leak_novote", "leak_ref", "split", "in_pool", "group", "heldout_score"]


class _Feeder:
    """Generator over (name, file_id, seg, bytes) to dispatch, with bounded in-flight items (backpressure).

    ``Pool.imap`` drains its input in a background thread; without the semaphore it would read the whole tar
    into memory. Runs in that thread: it only appends to its own lists.
    """

    def __init__(self, tar, max_inflight: int):
        self.tar, self.sem, self.stop = tar, threading.Semaphore(max_inflight), threading.Event()
        self.meta, self.skipped = None, []
        self.n_midi = self.n_low = 0

    def __iter__(self):
        for name, data in iter_tar_members(self.tar):
            if name.rsplit("/", 1)[-1] == "metadata.json" and self.meta is None:
                self.meta = load_metadata(data)
                continue
            key = parse_member_name(name)
            if key is None:
                continue
            self.n_midi += 1
            m = None if self.meta is None else self.meta.get(key)
            if m is None:
                self.skipped.append(dict(name=name, file_id=key[0], seg=key[1], reason="no metadata"))
                continue
            if m["audio_score"] < MIN_AUDIO_SCORE:
                self.n_low += 1
                continue
            while not self.sem.acquire(timeout=1.0):
                if self.stop.is_set():
                    return
            yield (name, key[0], key[1], data)


def _validation(rt: list, onset_err: list) -> dict:
    e = np.concatenate(onset_err) if onset_err else np.empty(0)
    fails = [n for n, ok in rt if not ok]
    mean = float(e.mean()) if len(e) else 0.0
    p95 = float(np.percentile(e, 95)) if len(e) else 0.0
    return dict(n_files=len(rt), n_rt_fail=len(fails), rt_fail=fails[:50], n_notes=int(len(e)),
                onset_err_mean_ms=mean, onset_err_p95_ms=p95,
                ok=bool(not fails and mean <= MAX_MEAN_ERR_MS and p95 <= MAX_P95_ERR_MS))


def build(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("DONE", "HELDOUT_SMALL"):
        (out / f).unlink(missing_ok=True)
    ensure_free_space(out, a.min_free_gb)
    feeder = _Feeder(a.tar, max_inflight=max(1, a.workers) * CHUNKSIZE * 4)
    writer = TokenStore.append_writer(out)
    rows, rt, onset_err = [], [], []
    try:
        # spawn: the feeder thread must not be forked along; workers import jazzloop afresh
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers, initializer=init_worker, initargs=(a.fingerprint, a.tokenizer)) as pool:
            for k, r in enumerate(pool.imap(process_member, iter(feeder), chunksize=CHUNKSIZE), 1):
                feeder.sem.release()
                if k % DISK_CHECK_EVERY == 0:
                    ensure_free_space(out, a.min_free_gb)
                    print(f"{k} members processed", flush=True)
                if "error" in r:
                    feeder.skipped.append(dict(name=r["name"], file_id=r["file_id"], seg=r["seg"], reason=r["error"]))
                    continue
                m = feeder.meta[(r["file_id"], r["seg"])]
                split = "heldout" if is_heldout(r["file_id"], a.heldout_frac) else "train"
                rows.append(dict(file_id=r["file_id"], seg=r["seg"], **m, n_notes=r["n_notes"],
                                 n_tokens=len(r["ids"]), seconds=r["seconds"], leak_main=r["leak_main"],
                                 leak_novote=r["leak_novote"], leak_ref=r["leak_ref"], split=split,
                                 in_pool=(split == "train") and r["leak_main"] < FP_MAIN["threshold"]
                                 and r["leak_novote"] < FP_NOVOTE["threshold"],
                                 group=r["file_id"], heldout_score=np.nan))
                writer.add(r["ids"], None)
                if "rt_ok" in r:
                    rt.append((r["name"], r["rt_ok"]))
                    onset_err.append(r["onset_err_ms"])
    finally:
        feeder.stop.set()
    if feeder.meta is None:
        raise SystemExit("metadata.json not found in the tar")
    writer.close(pd.DataFrame(rows, columns=COLUMNS))
    pd.DataFrame(feeder.skipped, columns=["name", "file_id", "seg", "reason"]).to_csv(out / "skipped.csv", index=False)
    summary = dict(midi_members=feeder.n_midi, low_audio_score=feeder.n_low, skipped=len(feeder.skipped),
                   kept=len(rows), heldout_frac=a.heldout_frac, min_audio_score=MIN_AUDIO_SCORE)
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"aria: {summary}", flush=True)

    results = Path(a.results) if a.results else guard.RESULTS_DIR
    results.mkdir(parents=True, exist_ok=True)
    val = _validation(rt, onset_err)
    (results / "tokenizer_validation_aria.json").write_text(json.dumps(val, indent=1))
    if not val["ok"]:
        print(f"WARNING: tokenizer validation on the Aria sample failed: {val}", file=sys.stderr)

    res = finalize_heldout(out, workers=a.workers, val_tokens=a.val_tokens, min_test_tokens=a.min_test_tokens,
                           tokenizer=a.tokenizer)
    print(f"held-out: {res['counts']}", flush=True)
    if res["heldout_small"]:
        print((out / "HELDOUT_SMALL").read_text(), file=sys.stderr)
        return 1
    (out / "DONE").write_text("ok\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default="data/raw/aria/aria-midi-v1-pruned-ext.tar.gz")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--heldout-frac", type=float, default=0.005)
    ap.add_argument("--out", default="data/corpus/aria")
    ap.add_argument("--fingerprint", default="data/fingerprint")
    ap.add_argument("--tokenizer", default="data/tokenizer/tsd10ms.json")
    ap.add_argument("--results", default=None, help="default: the project's results/ (jazzloop.guard.RESULTS_DIR)")
    ap.add_argument("--val-tokens", type=int, default=2_000_000)
    ap.add_argument("--min-test-tokens", type=int, default=5_000_000)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    a = ap.parse_args(argv)
    if a.workers < 1:
        ap.error("--workers must be >= 1 (MIDI parsing runs in worker processes)")
    return build(a)


if __name__ == "__main__":
    sys.exit(main())
