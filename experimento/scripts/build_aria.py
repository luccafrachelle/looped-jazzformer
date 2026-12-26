"""Stream the Aria-MIDI pruned tar into the pretraining TokenStore, with leakage scores and the held-out split.

usage: build_aria.py [--tar data/raw/aria/aria-midi-v1-pruned-ext.tar.gz] [--workers 16] [--heldout-frac 0.005]
         [--out data/corpus/aria] [--fingerprint data/fingerprint] [--tokenizer data/tokenizer/tsd10ms.json]
         [--results results] [--val-tokens 2000000] [--min-test-tokens 5000000] [--min-free-gb 10]
         [--timeout 300] [--startup-timeout 600] [--skip data/corpus/aria/stuck_members.txt] [--no-jtd]

The tar is never extracted: the main process reads it in stream mode, keeps members with audio_score >= 0.9
and hands their bytes to worker processes (symusic parsing, tokenizing, both fingerprint scores) through an
ordered ``Pool.imap``. Writes tokens.bin, offsets.npy and pieces.parquet in --out, skipped.csv (unparseable
or empty members), build_summary.json, then runs ``finalize_heldout`` and writes
<results>/tokenizer_validation_aria.json and the DONE marker. Exits 1 (no DONE) if aria_test is too small:
HELDOUT_SMALL is written and the build has to be repeated with --heldout-frac 0.01.

Held-out files (by hash of file_id) that match PiJAMA/JTD get split "heldout_leak": the held-out is drawn from
P-all, so they never reach train, aria_val, aria_test or heldout_dup. If a chunk of 64 members yields no result
for --timeout seconds (plus --startup-timeout for the first chunk), a worker died or hung: the build aborts naming
the member and adds it to <out>/stuck_members.txt, together with the deny-list in use; rerun with
--skip <out>/stuck_members.txt (the list accumulates across reruns).
Any abort (timeout, disk check, Ctrl-C) unblocks the feeder thread first so the pool shuts down.

The leak scores must cover JTD too: the build refuses (exit 1, before writing anything) unless
<fingerprint>/ref_meta.parquet has source == "JTD" rows (build_ref_index.py ... --jtd-notes
data/corpus/jtd/notes_long.parquet); ``--no-jtd`` overrides that check explicitly.
"""
import argparse
import collections
import functools
import itertools
import json
import multiprocessing as mp
import shutil
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

import jazzloop.guard as guard
from jazzloop.aria import (finalize_heldout, init_worker, is_heldout, iter_tar_members, load_metadata,
                           map_chunk, parse_member_name, process_member)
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
    into memory. Runs in that thread: it only appends to its own lists and to ``inflight`` (names dispatched,
    not yet consumed; the main thread pops them in the same order). Members named in ``skip`` (deny-list) are
    logged, not dispatched.
    """

    def __init__(self, tar, max_inflight: int, skip=frozenset()):
        self.tar, self.sem, self.stop = tar, threading.Semaphore(max_inflight), threading.Event()
        self.meta, self.skipped, self.skip, self.inflight = None, [], frozenset(skip), collections.deque()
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
            if name in self.skip:
                self.skipped.append(dict(name=name, file_id=key[0], seg=key[1], reason="deny-list (--skip)"))
                continue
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
            self.inflight.append(name)
            yield (name, key[0], key[1], data)


def _validation(rt: list, onset_err: list) -> dict:
    e = np.concatenate(onset_err) if onset_err else np.empty(0)
    fails = [n for n, ok in rt if not ok]
    mean = float(e.mean()) if len(e) else 0.0
    p95 = float(np.percentile(e, 95)) if len(e) else 0.0
    return dict(n_files=len(rt), n_rt_fail=len(fails), rt_fail=fails[:50], n_notes=int(len(e)),
                onset_err_mean_ms=mean, onset_err_p95_ms=p95,
                ok=bool(not fails and mean <= MAX_MEAN_ERR_MS and p95 <= MAX_P95_ERR_MS))


def _stuck(out: Path, mark_dir: Path, feeder: _Feeder, timeout: float) -> SystemExit:
    """Name the stuck member and write it, plus the current deny-list, to stuck_members.txt.

    Ordered imap waits on the oldest unconsumed chunk, so the stuck member is the oldest dispatched-but-unconsumed
    member whose worker marker (``.inflight/<pid>``) still names it; a healthy worker's marker names a later one.
    Falls back to the oldest unconsumed member if no marker matches.
    """
    marked = set()
    for f in mark_dir.iterdir():
        try:
            marked.add(f.read_text())
        except OSError:
            pass
    inflight = list(feeder.inflight)
    stuck = next((n for n in inflight if n in marked), inflight[0] if inflight else None)
    path = out / "stuck_members.txt"
    path.write_text("".join(n + "\n" for n in sorted(feeder.skip | ({stuck} if stuck else set()))))
    return SystemExit(f"no result for {timeout:.0f} s: a worker died or hung on {stuck or '?'} "
                      f"(added to {path}); rerun with --skip {path}")


def _consume(a, out: Path, mark_dir: Path, pool, feeder: _Feeder, worker, sink) -> None:
    """Ordered results with a timeout per chunk; disk check every DISK_CHECK_EVERY members.

    Chunks of CHUNKSIZE members are formed here and sent with ``imap(chunksize=1)``: same batching as
    ``imap(chunksize=64)``, but that one returns a plain generator without ``next(timeout=...)``.
    """
    it = pool.imap(functools.partial(map_chunk, worker), itertools.batched(feeder, CHUNKSIZE), chunksize=1)
    k = 0
    while True:
        # the first chunk also waits for worker spawn and the RefIndex loads: it gets the startup allowance
        wait = a.timeout + (a.startup_timeout if k == 0 else 0.0)
        try:
            chunk = it.next(timeout=wait)
        except StopIteration:
            return
        except mp.TimeoutError:
            raise _stuck(out, mark_dir, feeder, wait) from None
        for r in chunk:
            feeder.inflight.popleft()
            feeder.sem.release()
            k += 1
            if k % DISK_CHECK_EVERY == 0:
                ensure_free_space(out, a.min_free_gb)
                print(f"{k} members processed", flush=True)
            sink(r)


def check_jtd_refs(fp_dir) -> None:
    """Exit 1 unless the fingerprint references include JTD (ref_meta.parquet rows with source == "JTD")."""
    meta = Path(fp_dir) / "ref_meta.parquet"
    if not meta.is_file():
        raise SystemExit(f"{meta} not found: run build_ref_index.py first (pass --no-jtd to skip this check)")
    if not (pd.read_parquet(meta, columns=["source"])["source"] == "JTD").any():
        raise SystemExit(f"{meta} has no JTD references: the leak scores would miss JTD. Rebuild the index with "
                         "build_ref_index.py ... --jtd-notes data/corpus/jtd/notes_long.parquet, or pass --no-jtd "
                         "to build against PiJAMA only")


def build(a, worker=process_member, initializer=init_worker) -> int:
    """``worker``/``initializer`` are injectable for tests (they must be importable by spawned workers)."""
    if not a.no_jtd:
        check_jtd_refs(a.fingerprint)
    out = Path(a.out)
    # read the deny-list first: it is usually <out>/stuck_members.txt, which is cleared below
    skip = set(Path(a.skip).read_text().split()) if a.skip else set()
    out.mkdir(parents=True, exist_ok=True)
    for f in ("DONE", "HELDOUT_SMALL", "stuck_members.txt"):
        (out / f).unlink(missing_ok=True)
    mark_dir = out / ".inflight"
    shutil.rmtree(mark_dir, ignore_errors=True)
    mark_dir.mkdir()
    ensure_free_space(out, a.min_free_gb)
    feeder = _Feeder(a.tar, max_inflight=max(1, a.workers) * CHUNKSIZE * 4, skip=skip)
    writer = TokenStore.append_writer(out)
    rows, rt, onset_err = [], [], []

    def sink(r):
        if "error" in r:
            feeder.skipped.append(dict(name=r["name"], file_id=r["file_id"], seg=r["seg"], reason=r["error"]))
            return
        m = feeder.meta[(r["file_id"], r["seg"])]
        leak = r["leak_main"] >= FP_MAIN["threshold"] or r["leak_novote"] >= FP_NOVOTE["threshold"]
        # the held-out is drawn from P-all: a held-out file that leaks is set apart, never train/val/test
        split = (("heldout_leak" if leak else "heldout") if is_heldout(r["file_id"], a.heldout_frac)
                 else "train")
        rows.append(dict(file_id=r["file_id"], seg=r["seg"], **m, n_notes=r["n_notes"], n_tokens=len(r["ids"]),
                         seconds=r["seconds"], leak_main=r["leak_main"], leak_novote=r["leak_novote"],
                         leak_ref=r["leak_ref"], split=split, in_pool=(split == "train") and not leak,
                         group=r["file_id"], heldout_score=np.nan))
        writer.add(r["ids"], None)
        if "rt_ok" in r:
            rt.append((r["name"], r["rt_ok"]))
            onset_err.append(r["onset_err_ms"])

    # spawn: the feeder thread must not be forked along; workers import jazzloop afresh
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=initializer, initargs=(a.fingerprint, a.tokenizer, str(mark_dir))) as pool:
        try:
            _consume(a, out, mark_dir, pool, feeder, worker, sink)
        finally:
            # before Pool.__exit__: terminate() joins the task-handler thread, which may sit in the feeder
            feeder.stop.set()
    shutil.rmtree(mark_dir, ignore_errors=True)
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


def main(argv=None, **build_kw) -> int:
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
    ap.add_argument("--timeout", type=float, default=300.0,
                    help="abort if a chunk of 64 members (CHUNKSIZE) yields no result for this many seconds "
                    "(dead or hung worker); the first chunk also gets --startup-timeout")
    ap.add_argument("--startup-timeout", type=float, default=600.0,
                    help="extra allowance for the first chunk: worker spawn and loading both fingerprint indexes")
    ap.add_argument("--skip", default=None, help="file with member names to bypass (one per line), e.g. "
                    "<out>/stuck_members.txt of an aborted run, which accumulates across reruns")
    ap.add_argument("--no-jtd", action="store_true",
                    help="build even if the fingerprint references have no JTD rows (leaks to JTD go undetected)")
    a = ap.parse_args(argv)
    if a.workers < 1:
        ap.error("--workers must be >= 1 (MIDI parsing runs in worker processes)")
    return build(a, **build_kw)


if __name__ == "__main__":
    sys.exit(main())
