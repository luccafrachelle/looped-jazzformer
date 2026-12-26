"""Phase-0 benchmark and the D rule (PLAN §10 Phase 0, §6.5, §7.3): ``bench.py --minutes 10 [--out ...]``.

Measures G8, G20, L4 and Lr at r in {1, 4, 8, 12} with the real model (block-wise torch.compile, bf16 autocast,
fused AdamW, micro-batch 8 x accumulation 8 x 2048) on random tokens of the vocabulary, with
``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` (set by ``import jazzloop``) and a validation pass
(forward only, no grad) in the same process: training tok/s, validation tok/s (L4 at r = 1, 4, 8), peak memory,
GPU power and SM clock (nvidia-smi). If Lr at any r runs out of memory it is retried with micro-batch 4 x
accumulation 16 (outside the except block, after freeing), ``lr_fits_micro8`` is false and the plan B is
reported (micro 4 x accum 16, or per-iteration activation checkpointing). Also recorded: the device memory, the
max peak reserved memory over the Lr depths and the headroom (``low_headroom`` if < 2 GB; record only).

D rule (PLAN §7.3): the largest D in {1e9, 1.5e9, 2e9} whose PRE hours, summed over the 4 arms and with the
validation included (the formula of notes/calc/budget_v2.py: Aria-val every 500 steps, PiJAMA-val and L4/Lr at
r = 1 and 8 every 4th evaluation), are <= 50; ``D: null`` if none fits. Lr's training throughput averages the
time per token over its depth distribution (linear in r between the measured depths).

Writes results/phase0_bench.json (no runs/ directory is created).
"""
import argparse
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _var, _sub in (("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"),
                   ("ZIG_GLOBAL_CACHE_DIR", "zig")):
    os.environ.setdefault(_var, str(_ROOT / ".cache" / _sub))  # P2: compiler caches stay in the project

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_configs as mc  # noqa: E402

from jazzloop import ROOT, env_info  # noqa: E402

ARMS = ("G8", "L4", "G20", "Lr")
BATCH = 64 * 2048
ARIA_VAL, PIJ_VAL = 2e6, 2.7e6  # validation tokens (budget_v2.py)
EVAL_EVERY, SLOW_EVERY = 500, 4
D_CHOICES = (1_000_000_000, 1_500_000_000, 2_000_000_000)
BUDGET_H = 50.0
LR_RS = (1, 4, 8, 12)
L4_EVAL_RS = (1, 4, 8)
LOW_HEADROOM_GB = 2.0
COMPILE_EST_S = 45.0
PLAN_B = "micro-batch 4 x accumulation 16 (same global batch), or per-iteration activation checkpointing"


# ---------------------------------------------------------------- D rule (pure)

def lr_pmf(mean: float = 4.0, sigma: float = 0.5, cap: int = 12, n: int = 4001) -> dict[int, float]:
    """P(r) of r = min(cap, 1 + Poisson(e^tau)), tau ~ N(ln(mean - 1) - sigma^2/2, sigma) (jazzloop.depth)."""
    mu = math.log(mean - 1) - sigma ** 2 / 2
    tau = np.linspace(mu - 8 * sigma, mu + 8 * sigma, n)
    w = np.exp(-0.5 * ((tau - mu) / sigma) ** 2)
    w /= w.sum()
    lam = np.exp(tau)
    pk, out, acc = np.exp(-lam), {}, 0.0
    for k in range(cap - 1):
        out[k + 1] = float((w * pk).sum())
        acc += out[k + 1]
        pk = pk * lam / (k + 1)
    out[cap] = 1.0 - acc
    return out


def lr_train_tps(tps_by_r: dict[int, float], pmf: dict[int, float] | None = None) -> float:
    """Effective Lr training tok/s: 1 / E_r[seconds per token], interpolated linearly in r."""
    pmf = pmf or lr_pmf()
    rs = sorted(tps_by_r)
    spt = [1.0 / tps_by_r[r] for r in rs]
    return 1.0 / sum(p * float(np.interp(r, rs, spt)) for r, p in pmf.items())


def pre_hours(arm: str, tokens: float, train_tps: float, eval_tps: dict) -> float:
    """PRE hours of one arm: training plus validation (budget_v2.run_pre with measured throughputs).
    ``eval_tps``: {r: tok/s} (GPT: {None: tok/s}; L4 and Lr need r = 1, 4, 8)."""
    steps = int(tokens // BATCH)
    n = steps // EVAL_EVERY + 1
    n4 = n // SLOW_EVERY + 1
    looped = arm in ("L4", "Lr")
    main = eval_tps[4] if looped else eval_tps[None]
    s = tokens / train_tps + n * ARIA_VAL / main + n4 * PIJ_VAL / main
    if looped:
        s += n4 * (ARIA_VAL / eval_tps[1] + ARIA_VAL / eval_tps[8])
    return s / 3600


def d_rule(train_tps: dict[str, float], eval_tps: dict[str, dict], candidates=D_CHOICES,
           budget_h: float = BUDGET_H) -> dict:
    """{"D": largest candidate with sum of the 4 arms' PRE hours <= budget (None if none), "hours": {D: {...}}}."""
    hours, best = {}, None
    for D in candidates:
        h = {a: pre_hours(a, D, train_tps[a], eval_tps[a]) for a in ARMS}
        h["total"] = sum(h.values())
        hours[str(int(D))] = h
        if h["total"] <= budget_h:
            best = int(D) if best is None else max(best, int(D))
    return {"D": best, "hours": hours, "budget_h": budget_h}


# ---------------------------------------------------------------- measurement (GPU)

class GpuSampler(threading.Thread):
    def __init__(self, every: float = 2.0):
        super().__init__(daemon=True)
        self.every, self.samples, self.halt = every, [], threading.Event()

    def run(self) -> None:
        while not self.halt.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=10).stdout.strip().splitlines()
                if out:
                    self.samples.append([float(x) for x in out[0].split(",")])
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
            self.halt.wait(self.every)

    def summary(self) -> dict:
        if not self.samples:
            return {"power_w": None, "clock_mhz": None, "temp_c": None}
        a = np.asarray(self.samples)
        return {"power_w": float(a[:, 0].mean()), "clock_mhz": float(a[:, 1].mean()), "temp_c": float(a[:, 2].max())}


def bench_one(arm: str, r: int | None, seconds: float, eval_rs, micro_bs: int = 8, accum: int = 8,
              seq: int = 2048, eval_batches: int = 16) -> dict:
    import torch

    from jazzloop.model import ModelConfig, build_model, compile_regional
    from jazzloop.train_loop import ADAM_EPS, lm_loss, param_groups

    model = opt = x = gpu = None
    try:
        dev = torch.device("cuda")
        torch.manual_seed(0)
        cfg = ModelConfig(**mc.arm_model(arm))
        model = build_model(cfg).to(dev)
        compile_regional(model)
        opt = torch.optim.AdamW(param_groups(model, 0.1), lr=1e-4, betas=(0.9, 0.95), eps=ADAM_EPS, fused=True)
        torch.cuda.reset_peak_memory_stats()
        x = torch.randint(3, cfg.vocab, (micro_bs, seq + 1), device=dev)

        def step():
            for _ in range(accum):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = lm_loss(model, x[:, :-1], x[:, 1:], r) / (micro_bs * seq * accum)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        t0 = time.time()
        for _ in range(2):  # compile and warm up
            step()
        torch.cuda.synchronize()
        compile_s = time.time() - t0
        gpu = GpuSampler()
        gpu.start()
        n, t0 = 0, time.time()
        while n < 2 or time.time() - t0 < seconds:
            step()
            n += 1
            torch.cuda.synchronize()
        train_s = time.time() - t0
        gpu.halt.set()
        gpu.join(timeout=15)
        model.eval()
        eval_tps = {}
        with torch.no_grad():
            for er in eval_rs:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model(x[:, :-1]) if er is None else model(x[:, :-1], er)  # warm-up (recompiles for a new r)
                torch.cuda.synchronize()
                t1 = time.time()
                for _ in range(eval_batches):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(x[:, :-1]) if er is None else model(x[:, :-1], er)
                        torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                                          x[:, 1:].reshape(-1))
                torch.cuda.synchronize()
                eval_tps["none" if er is None else str(er)] = eval_batches * micro_bs * seq / (time.time() - t1)
        out = {"arm": arm, "r": r, "micro_bs": micro_bs, "accum": accum, "steps": n, "train_s": train_s,
               "compile_s": compile_s, "train_tok_s": n * micro_bs * accum * seq / train_s, "eval_tok_s": eval_tps,
               "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
               "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9, "oom": False, **gpu.summary()}
        return out
    finally:  # drop the model, optimizer and batch even on OOM
        if gpu is not None:
            gpu.halt.set()
        del model, opt, x
        gc.collect()
        torch.cuda.empty_cache()


def plan_configs() -> list[tuple]:
    return [("G8", None, (None,)), ("G20", None, (None,)), ("L4", 4, L4_EVAL_RS)] + [("Lr", r, (r,)) for r in LR_RS]


def _free() -> None:
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def measure(minutes: float, bench_fn=None) -> list[dict]:
    """Every config of ``plan_configs`` for minutes / n seconds each. An OOM is recorded and, for Lr, retried
    with micro-batch 4 x accumulation 16 *outside* the except block (its traceback pins the failed frame)."""
    import torch

    bench_fn = bench_fn or bench_one
    plan = plan_configs()
    per = minutes * 60 / len(plan)
    out = []
    for arm, r, ers in plan:
        print(f"bench: {arm} r={r} ...", flush=True)
        res, oom = None, False
        try:
            res = bench_fn(arm, r, per, ers)
        except torch.OutOfMemoryError:
            oom = True
        if oom:
            _free()
            print(f"bench: {arm} r={r}: out of memory with micro-batch 8", flush=True)
            res = {"arm": arm, "r": r, "micro_bs": 8, "oom": True}
            if arm == "Lr":
                retry_oom = False
                try:
                    res = {**bench_fn(arm, r, per, ers, micro_bs=4, accum=16), "oom_micro8": True}
                except torch.OutOfMemoryError:
                    retry_oom = True
                if retry_oom:
                    _free()
                    res["oom_micro4"] = True
        print(f"bench: {json.dumps(res)}", flush=True)
        out.append(res)
    return out


def summarize(rows: list[dict], total_mem_gb: float | None = None) -> dict:
    by = {(r["arm"], r["r"]): r for r in rows}
    if any(r.get("train_tok_s") is None for r in rows):
        missing = [f"{r['arm']} r={r['r']}" for r in rows if r.get("train_tok_s") is None]
        return {"D": None, "error": f"no throughput for {', '.join(missing)}", **memory_summary(rows, total_mem_gb)}
    train = {"G8": by[("G8", None)]["train_tok_s"], "G20": by[("G20", None)]["train_tok_s"],
             "L4": by[("L4", 4)]["train_tok_s"],
             "Lr": lr_train_tps({r: by[("Lr", r)]["train_tok_s"] for r in LR_RS})}
    ev = {"G8": {None: by[("G8", None)]["eval_tok_s"]["none"]}, "G20": {None: by[("G20", None)]["eval_tok_s"]["none"]},
          "L4": {r: by[("L4", 4)]["eval_tok_s"][str(r)] for r in L4_EVAL_RS},
          "Lr": {r: by[("Lr", r)]["eval_tok_s"][str(r)] for r in LR_RS}}
    res = d_rule(train, ev)
    return {**res, "train_tok_s": train, **memory_summary(rows, total_mem_gb)}


def memory_summary(rows: list[dict], total_mem_gb: float | None) -> dict:
    """Lr fits with micro-batch 8 only if no measured r ran out of memory (the peak is not always at r = 12).
    Headroom = device memory - max peak reserved over the Lr depths; < 2 GB is flagged (record only)."""
    lr = [r for r in rows if r["arm"] == "Lr"]
    fits = not any(r.get("oom") or r.get("oom_micro8") for r in lr)
    peaks = [r["peak_reserved_gb"] for r in lr if r.get("peak_reserved_gb") is not None]
    peak = max(peaks) if peaks else None
    head = None if peak is None or total_mem_gb is None else total_mem_gb - peak
    return {"lr_fits_micro8": fits, "plan_b": None if fits else PLAN_B, "total_memory_gb": total_mem_gb,
            "lr_peak_reserved_gb": peak, "lr_headroom_gb": head,
            "low_headroom": bool(head is not None and head < LOW_HEADROOM_GB)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase0_bench.json"))
    a = ap.parse_args(argv)
    import torch

    if not torch.cuda.is_available():
        print("bench: needs a CUDA GPU", file=sys.stderr)
        return 1
    torch.set_float32_matmul_precision("high")
    n = len(plan_configs())
    print(f"bench: {n} configs x {a.minutes * 60 / n:.0f} s timed = {a.minutes:g} min, plus compile/warm-up and "
          f"validation (~{COMPILE_EST_S:.0f} s per config): expect ~{a.minutes + n * COMPILE_EST_S / 60:.0f} min "
          f"in total", flush=True)
    rows = measure(a.minutes)
    summ = summarize(rows, torch.cuda.get_device_properties(0).total_memory / 1e9)
    out = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": a.minutes, "env": env_info(),
           "lr_r_pmf": lr_pmf(), **summ, "configs": rows}
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"bench: D = {summ['D']}; hours {json.dumps(summ.get('hours'))}")
    if summ.get("plan_b"):
        print(f"bench: Lr does not fit with micro-batch 8: plan B = {PLAN_B}")
    if summ.get("low_headroom"):
        print(f"bench: low memory headroom for Lr: {summ['lr_headroom_gb']:.1f} GB (< {LOW_HEADROOM_GB:g} GB)")
    print(f"bench: wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
