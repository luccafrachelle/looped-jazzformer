"""train(): WSD schedule (smoke, sweep, pre) and the branch protocol (ft, scr), gradient accumulation,
checkpoints with exact resume, monitors, divergence and disk guards (PLAN §7).

Run directory layout: config.yaml, log.csv, val.csv, monitors.csv, branches.csv (ft/scr), gpu.csv,
ckpt/{last,decay_start,branch_base}.pt (full state), final.pt (smoke/sweep/pre) or best.pt (ft/scr) with the
weights only (``{"model", "model_cfg"}``), and one mark: DONE, DIVERGED / SPIKE (exit 3) or DISKFULL (exit 4).

Exact resume: ``ckpt/last.pt`` holds the model, optimizer, position (constant phase, or branch b and its inner
step), best branch bpn, divergence monitor (loss EMA), depth sampler, RNGs and the byte length of every CSV log
(rows written after the checkpoint are cut on resume). Data batches are a pure function of the step.
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
import random
import shutil
import subprocess
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from . import env_info
from .config import WSD_REGIMES, RunConfig, resolve_path, validate
from .corpus import NoteStore, TokenStore
from .data import JazzWindows, PretrainStream, fixed_subset, jazz_step_batches, step_batches, steps_per_epoch
from .depth import DepthSampler
from .evaluate import evaluate_pieces
from .model import build_model, compile_regional
from .tokenizer import Tok, load_tok

MIN_FREE_GB = 10.0
ADAM_EPS = 1e-8
EMA_HALF_LIFE = 100
SPIKE_FACTOR, SPIKE_RECOVER, SPIKE_WINDOW = 2.0, 1.1, 500
MONITOR_EVERY = 100
VAL_R = 4  # Lr (and L4) are validated at r = 4
SLOW_RS = (1, 8)
NORECUR_REL, NORECUR_AFTER = 0.01, 0.25
GPU_POLL_S = 30
EXIT_CODES = {"DONE": 0, "DIVERGED": 3, "SPIKE": 3, "DISKFULL": 4}
RESUME_IGNORED = {"data_workers", "compile", "data_dir", "tokenizer"}  # may change between attempts

LOG_COLS = ["step", "tokens", "lr", "loss", "loss_ema", "grad_norm", "tok_s", "r", "mem_gb", "phase"]
VAL_COLS = ["step", "tokens", "phase", "set", "r", "stride", "bpn"]
MON_COLS = ["step", "phase", "r", "state_norm", "token_cos", "wh_we_ratio"]
BRANCH_COLS = ["b_epoch", "b_step", "branch_len", "val_bpn", "train_bpn", "tokens_seen"]
GPU_QUERY = "power.draw,clocks.sm,temperature.gpu,utilization.gpu"


# ---------------------------------------------------------------- schedules, optimizer groups, loss

def wsd_lr(step: int, total_steps: int, warmup: int, peak: float, decay_frac: float) -> float:
    """Linear warmup from 0, plateau at ``peak``, linear decay to 0 over the last ``decay_frac`` of the steps."""
    if warmup > 0 and step < warmup:
        return peak * step / warmup
    n_decay = round(decay_frac * total_steps)
    if n_decay > 0 and step >= total_steps - n_decay:
        return peak * max(0, total_steps - step) / n_decay
    return peak


def decay_start_step(total_steps: int, decay_frac: float) -> int:
    return total_steps - round(decay_frac * total_steps)


def branch_lr(step: int, b_step: int | None, branch_len: int, warmup: int, peak: float) -> float:
    """Warmup then constant; inside the branch started at ``b_step`` (None: constant phase), linear from the
    constant value to 0 at ``b_step + branch_len``."""
    lr = peak * step / warmup if warmup > 0 and step < warmup else peak
    if b_step is not None:
        lr *= max(0, b_step + branch_len - step) / branch_len
    return lr


def param_groups(model: torch.nn.Module, wd: float) -> list[dict]:
    """Weight decay on matrices (ndim >= 2) except the tied embedding; none on norms."""
    emb = model.emb.weight
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 and p is not emb else no_decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lm_loss(model, x: torch.Tensor, tgt: torch.Tensor, r: int | None) -> torch.Tensor:
    """Summed next-token NLL (nats) over targets != -100."""
    logits = model(x) if r is None else model(x, r)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), ignore_index=-100,
                           reduction="sum")


# ---------------------------------------------------------------- divergence

class DivergenceMonitor:
    """NaN/Inf -> DIVERGED. A loss > 2x its EMA (half-life 100 steps) opens a spike with ``ema_pre``, the EMA
    before it. The spike closes once the EMA, having risen above 1.1 ema_pre, is back to <= 1.1 ema_pre; if
    after 500 steps it is still above -> SPIKE. Neither fires during warmup (the EMA is still updated)."""

    def __init__(self, warmup: int, half_life: float = EMA_HALF_LIFE):
        self.warmup = warmup
        self.alpha = 1 - 0.5 ** (1 / half_life)
        self.ema: float | None = None
        self.spike_start: int | None = None
        self.ema_pre: float | None = None
        self.exceeded = False

    def update(self, step: int, loss: float) -> tuple[str, str] | None:
        if not math.isfinite(loss):
            return ("DIVERGED", f"step {step}: non-finite loss {loss}") if step >= self.warmup else None
        if self.ema is None:
            self.ema = loss
            return None
        if step >= self.warmup and self.spike_start is None and loss > SPIKE_FACTOR * self.ema:
            self.spike_start, self.ema_pre, self.exceeded = step, self.ema, False
        self.ema += self.alpha * (loss - self.ema)
        if self.spike_start is None:
            return None
        high = self.ema > SPIKE_RECOVER * self.ema_pre
        self.exceeded |= high
        if self.exceeded and not high:
            self._close()
        elif step - self.spike_start >= SPIKE_WINDOW:
            if high:
                return ("SPIKE", f"step {step}: loss EMA {self.ema:.4f} still > {SPIKE_RECOVER} x {self.ema_pre:.4f} "
                                 f"{SPIKE_WINDOW} steps after the spike at step {self.spike_start}")
            self._close()
        return None

    def _close(self) -> None:
        self.spike_start, self.ema_pre, self.exceeded = None, None, False

    def state_dict(self) -> dict:
        return {"ema": self.ema, "spike_start": self.spike_start, "ema_pre": self.ema_pre, "exceeded": self.exceeded}

    def load_state_dict(self, s: dict) -> None:
        self.ema, self.spike_start, self.ema_pre = s["ema"], s["spike_start"], s["ema_pre"]
        self.exceeded = s["exceeded"]


# ---------------------------------------------------------------- logs, evaluation sets, gpu poller

class CsvLog:
    """Append-only CSV with a header; ``size()`` is checkpointed and ``truncate`` cuts rows after it on resume."""

    def __init__(self, path: Path, cols: list[str]):
        self.path, self.cols = path, cols
        new = not path.exists() or path.stat().st_size == 0
        self.f = open(path, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(cols)
            self.f.flush()

    def row(self, **kw) -> None:
        self.w.writerow(["" if kw.get(c) is None else kw[c] for c in self.cols])
        self.f.flush()

    def size(self) -> int:
        self.f.flush()
        return self.f.tell()

    def close(self) -> None:
        self.f.close()


@dataclass
class ValSet:
    name: str
    store: TokenStore
    ids: np.ndarray
    tok: Tok


def eval_bpn(model, vs: ValSet, r: int | None, stride: int, micro_bs: int, seq_len: int) -> float:
    df = evaluate_pieces(model, vs.store, vs.ids, vs.tok, r=r, stride=stride, micro_bs=micro_bs, seq_len=seq_len)
    return float(df["bits_total"].sum()) / float(df["n_notes"].sum())  # bpn, as in summarize()


class GpuPoller(threading.Thread):
    """Appends ``nvidia-smi --query-gpu=...`` to gpu.csv every 30 s."""

    def __init__(self, path: Path, step_fn, every: float = GPU_POLL_S):
        super().__init__(daemon=True)
        self.path, self.step_fn, self.every = path, step_fn, every
        self.halt = threading.Event()

    def run(self) -> None:
        new = not self.path.exists()
        with open(self.path, "a") as f:
            if new:
                f.write("time,step," + GPU_QUERY + "\n")
            while True:
                try:
                    out = subprocess.run(["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader"],
                                         capture_output=True, text=True, timeout=20).stdout.strip()
                    if out:
                        f.write(f"{time.time():.0f},{self.step_fn()},{out.splitlines()[0]}\n")
                        f.flush()
                except (OSError, subprocess.SubprocessError):
                    pass
                if self.halt.wait(self.every):
                    return


# ---------------------------------------------------------------- control flow

class _Killed(Exception):
    """Test hook: simulates a hard kill (nothing more is written)."""


class _Stop(Exception):
    def __init__(self, status: str, msg: str):
        super().__init__(msg)
        self.status, self.msg = status, msg


def _weights(model, dtype) -> dict:
    return {k: (v.detach().to("cpu", dtype) if v.is_floating_point() else v.detach().cpu())
            for k, v in model.state_dict().items()}


def _init_seed(cfg: RunConfig) -> int:
    """P19: scr draws its init from ``seed``; the WSD regimes from ``model_seed`` (ft loads ``init_from``)."""
    return cfg.seed if cfg.regime == "scr" else cfg.model_seed


def _fresh_model(cfg: RunConfig, device) -> torch.nn.Module:
    torch.manual_seed(_init_seed(cfg))
    model = build_model(cfg.model)
    if cfg.init_from is not None:
        ck = torch.load(resolve_path(cfg.init_from), map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
    return model.to(device)


def _train_seed(cfg: RunConfig) -> int:
    """Dropout (and any other torch/numpy draw during training) depends on ``seed`` only."""
    return cfg.data_seed + 1000 * cfg.seed + 1


def _seed_all(s: int) -> None:
    torch.manual_seed(s)
    np.random.seed(s % 2 ** 32)
    random.seed(s)


def _rng_state() -> dict:
    _, key, pos, has_gauss, gauss = np.random.get_state(legacy=True)
    st = {"torch": torch.get_rng_state(), "numpy": {"key": torch.from_numpy(key.astype(np.int64)), "pos": int(pos),
                                                    "has_gauss": int(has_gauss), "gauss": float(gauss)},
          "python": random.getstate()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state()
    return st


def _set_rng_state(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    n = st["numpy"]
    np.random.set_state(("MT19937", n["key"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["gauss"]))
    random.setstate(st["python"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state(st["cuda"])


def _plain(d: dict) -> dict:
    """str subclasses (torch's TorchVersion) -> str, so yaml.safe_dump accepts them."""
    return json.loads(json.dumps(d, default=str))


def _cfg_diff(a: dict, b: dict) -> list[str]:
    keys = (set(a) | set(b)) - RESUME_IGNORED
    return sorted(k for k in keys if a.get(k) != b.get(k))


class _Run:
    def __init__(self, cfg: RunConfig, run_dir: Path, device, stop_after: int | None):
        self.cfg, self.dir, self.device, self.stop_after = cfg, run_dir, torch.device(device), stop_after
        self.ckpt_dir = run_dir / "ckpt"
        self.tokens_per_step = cfg.micro_bs * cfg.accum * cfg.seq_len
        self.looped = cfg.model.arch == "looped"
        self.executed = 0
        self.it = None
        self.gpu = None
        self.logs: dict[str, CsvLog] = {}
        # position and protocol state (all checkpointed)
        self.step = 0  # optimizer steps done in the constant/WSD trajectory
        self.in_branch, self.b_index, self.b_inner = False, 0, 0
        self.best_bpn: float | None = None
        self.stopped = False
        self.norecur_streak, self.norecur_alerted = 0, False

    # -------------------------------------------------------- setup

    def setup(self) -> None:
        cfg, dev = self.cfg, self.device
        self.tok = load_tok(resolve_path(cfg.tokenizer))
        if self.tok.vocab_size != cfg.model.vocab:
            raise ValueError(f"tokenizer has {self.tok.vocab_size} tokens, model vocab is {cfg.model.vocab}")
        data = resolve_path(cfg.data_dir)
        self.pj_tokens = TokenStore(data / "pijama" / "tokens") if (
            cfg.train_set == "pijama" or "pijama_val" in cfg.val_sets) else None
        if cfg.train_set == "aria":
            store = TokenStore(data / "aria")
            self.stream = PretrainStream(store, store.pieces["in_pool"].astype(bool).to_numpy(), cfg.seq_len,
                                         seed=cfg.data_seed)
        else:
            notes = NoteStore(data / "pijama" / "notes")
            self.ds = JazzWindows(notes, self.tok, "train", cfg.seq_len, augment=cfg.augment,
                                  seed=cfg.data_seed + 1000 * cfg.seed, piece_ids=cfg.piece_ids)
        self.val = {}
        for name in cfg.val_sets:
            if name == "aria_val":
                st = TokenStore(data / "aria")
                self.val[name] = ValSet(name, st, st.ids("aria_val"), self.tok)
            else:
                self.val[name] = ValSet(name, self.pj_tokens, self.pj_tokens.ids("val"), self.tok)
        self.train_subset = None
        if cfg.regime == "scr" and cfg.train_subset_tokens:
            self.train_subset = ValSet("train_subset", self.pj_tokens,
                                       fixed_subset(self.pj_tokens, "train", cfg.train_subset_tokens), self.tok)
        if cfg.regime in WSD_REGIMES:
            self.total_steps = math.ceil(cfg.total_tokens / self.tokens_per_step)
            self.spe = None
        else:
            ids = self.pj_tokens.ids("train") if cfg.piece_ids is None else np.asarray(cfg.piece_ids)
            n_tokens = int(self.pj_tokens.lengths[ids].sum())
            self.spe = steps_per_epoch(n_tokens, cfg.seq_len, cfg.micro_bs * cfg.accum)
            self.b_steps = [round(b * self.spe) for b in cfg.branch_epochs]
            self.b_lens = [round(cfg.branch_frac * b) for b in self.b_steps]
            if min(self.b_steps) < 1 or min(self.b_lens) < 1:
                raise ValueError(f"degenerate branches: b_steps {self.b_steps}, lengths {self.b_lens} "
                                 f"(steps_per_epoch {self.spe})")

        self.model = _fresh_model(cfg, dev)
        if cfg.compile and dev.type == "cuda":
            compile_regional(self.model)
        self.opt = torch.optim.AdamW(param_groups(self.model, cfg.weight_decay), lr=cfg.lr, betas=cfg.betas,
                                     eps=ADAM_EPS, fused=dev.type == "cuda")
        self.sampler = (DepthSampler(cfg.model.r_mean, cfg.model.r_sigma, cfg.model.r_cap,
                                     seed=cfg.data_seed + 7 + 1000 * cfg.seed)
                        if self.looped and cfg.model.r_mode == "pln" else None)
        self.mon = DivergenceMonitor(cfg.warmup_steps)
        self.amp = torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()

    def open_logs(self, offsets: dict | None) -> None:
        files = {"log": ("log.csv", LOG_COLS), "val": ("val.csv", VAL_COLS), "monitors": ("monitors.csv", MON_COLS)}
        if self.cfg.regime not in WSD_REGIMES:
            files["branches"] = ("branches.csv", BRANCH_COLS)
        for key, (fname, cols) in files.items():
            p = self.dir / fname
            if offsets is None:
                p.unlink(missing_ok=True)  # fresh start: rows from an attempt killed before its first checkpoint
            elif p.exists():
                os.truncate(p, min(offsets.get(key, 0), p.stat().st_size))
            self.logs[key] = CsvLog(p, cols)

    def start(self) -> None:
        last = self.ckpt_dir / "last.pt"
        if last.exists():
            ck = torch.load(last, map_location="cpu", weights_only=True)
            diff = _cfg_diff(ck["run_cfg"], self.cfg.to_dict())
            if diff:
                raise ValueError(f"{last}: config changed since the checkpoint in {diff}")
            self._restore(ck)
            self.open_logs(ck["state"]["logs"])
            self._new_iter(self.position())
            _set_rng_state(ck["rng"])
        else:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "config.yaml").write_text(yaml.safe_dump({**self.cfg.to_dict(), "env": _plain(env_info())},
                                                                 sort_keys=False))
            self.open_logs(None)
            self._new_iter(0)
            _seed_all(_train_seed(self.cfg))
        if self.device.type == "cuda" and shutil.which("nvidia-smi"):
            self.gpu = GpuPoller(self.dir / "gpu.csv", lambda: self.position())
            self.gpu.start()

    def position(self) -> int:
        return self.b_steps[self.b_index] + self.b_inner if self.in_branch else self.step

    def _new_iter(self, start_step: int) -> None:
        """Batches from ``start_step`` on. Callers restore the RNGs afterwards, so creating the loader (which
        draws a base seed from torch's RNG) never shifts the training RNG stream."""
        self.close_iter()
        cfg = self.cfg
        if cfg.train_set == "aria":
            self.it = step_batches(self.stream, start_step, cfg.micro_bs, cfg.accum)
        else:
            self.it = jazz_step_batches(self.ds, start_step, cfg.micro_bs, cfg.accum, workers=cfg.data_workers)

    def close_iter(self) -> None:
        if self.it is not None:
            self.it.close()
            self.it = None

    # -------------------------------------------------------- checkpoints

    def _check_disk(self) -> None:
        free = shutil.disk_usage(self.dir).free
        if free < MIN_FREE_GB * 1e9:
            raise _Stop("DISKFULL", f"step {self.position()}: {free / 1e9:.1f} GB free < {MIN_FREE_GB:.0f} GB, "
                                    f"checkpoint not written")

    def _atomic_save(self, obj, path: Path) -> None:
        self._check_disk()
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _full_state(self) -> dict:
        return {
            "model": self.model.state_dict(), "model_cfg": dataclasses.asdict(self.cfg.model),
            "optimizer": self.opt.state_dict(),
            "state": {"step": self.step, "in_branch": self.in_branch, "b_index": self.b_index,
                      "b_inner": self.b_inner, "best_bpn": self.best_bpn, "stopped": self.stopped,
                      "norecur_streak": self.norecur_streak, "norecur_alerted": self.norecur_alerted,
                      "div": self.mon.state_dict(), "logs": {k: v.size() for k, v in self.logs.items()}},
            "depth": self.sampler.state_dict() if self.sampler is not None else None,
            "rng": _rng_state(), "run_cfg": self.cfg.to_dict(),
        }

    def _restore(self, ck: dict, protocol: bool = True) -> None:
        """Model, optimizer, sampler, loss EMA; with ``protocol`` also the position and branch bookkeeping."""
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        if self.sampler is not None:
            self.sampler.load_state_dict(ck["depth"])
        s = ck["state"]
        self.mon.load_state_dict(s["div"])
        self.step = s["step"]
        if protocol:
            self.in_branch, self.b_index, self.b_inner = s["in_branch"], s["b_index"], s["b_inner"]
            self.best_bpn, self.stopped = s["best_bpn"], s["stopped"]
            self.norecur_streak, self.norecur_alerted = s["norecur_streak"], s["norecur_alerted"]

    def save_full(self, name: str) -> None:
        self._atomic_save(self._full_state(), self.ckpt_dir / name)

    def save_weights(self, name: str) -> None:
        dtype = torch.float32 if self.cfg.final_dtype == "fp32" else torch.bfloat16
        self._atomic_save({"model": _weights(self.model, dtype), "model_cfg": dataclasses.asdict(self.cfg.model)},
                          self.dir / name)

    # -------------------------------------------------------- one optimizer step

    def _r(self) -> int | None:
        if not self.looped:
            return None
        return self.sampler.sample() if self.sampler is not None else self.cfg.model.r_fixed

    def train_step(self, lr: float, phase: str) -> None:
        pos = self.position()
        t0 = time.perf_counter()
        batch = next(self.it)
        for g in self.opt.param_groups:
            g["lr"] = lr
        mbs = []
        for item in batch:
            ids, mask = item if isinstance(item, (list, tuple)) else (item, None)
            tgt = ids[:, 1:].clone()
            if mask is not None:
                tgt[~mask] = -100
            mbs.append((ids[:, :-1], tgt))
        n_tgt = max(1, sum(int((t != -100).sum()) for _, t in mbs))
        total = torch.zeros((), device=self.device)
        rs = []
        for x, t in mbs:
            r = self._r()
            rs.append(r)
            x, t = x.to(self.device, non_blocking=True), t.to(self.device, non_blocking=True)
            with self.amp:
                loss = lm_loss(self.model, x, t, r) / n_tgt
            loss.backward()
            total += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        loss_v, gn_v = float(total), float(gn)
        dt = time.perf_counter() - t0
        self.executed += 1
        if self.stop_after is not None and self.executed >= self.stop_after:
            raise _Killed()
        ev = self.mon.update(pos, loss_v)
        mem = torch.cuda.max_memory_allocated() / 1e9 if self.device.type == "cuda" else 0.0
        self.logs["log"].row(step=pos, tokens=(pos + 1) * self.tokens_per_step, lr=lr, loss=loss_v,
                             loss_ema=self.mon.ema, grad_norm=gn_v, tok_s=round(self.tokens_per_step / dt, 1),
                             r="-".join(str(r) for r in rs) if self.looped else None, mem_gb=round(mem, 3),
                             phase=phase)
        if self.looped and (pos + 1) % MONITOR_EVERY == 0:
            m = self.model.monitors()
            self.logs["monitors"].row(step=pos, phase=phase, r=rs[-1],
                                      state_norm=" ".join(f"{v:.4g}" for v in m["state_norm"]),
                                      token_cos=m["token_cos"], wh_we_ratio=m["wh_we_ratio"])
        if ev is not None:
            raise _Stop(*ev)

    # -------------------------------------------------------- evaluation

    def _bpn(self, vs: ValSet, r: int | None, stride: int) -> float:
        return eval_bpn(self.model, vs, r, stride, self.cfg.micro_bs, self.cfg.seq_len)

    def validate_wsd(self, phase: str) -> None:
        """Non-overlapping windows. fast: first val set at r = 4; slow/final: also r = 1, 8 and the other sets."""
        cfg, step = self.cfg, self.step
        tokens = step * self.tokens_per_step
        main_r = VAL_R if self.looped else None
        full = phase in ("slow", "final")
        res = {}
        for i, name in enumerate(cfg.val_sets):
            if i > 0 and not full:
                break
            rs = [main_r] + (list(SLOW_RS) if full and self.looped and i == 0 else [])
            for r in rs:
                b = self._bpn(self.val[name], r, cfg.seq_len)
                res[(name, r)] = b
                self.logs["val"].row(step=step, tokens=tokens, phase=phase, set=name, r=r, stride=cfg.seq_len,
                                     bpn=b)
        if full and self.looped and cfg.regime == "pre":
            self._norecur(res, tokens)

    def _norecur(self, res: dict, tokens: int) -> None:
        main = self.cfg.val_sets[0]
        b1, b4 = res[(main, 1)], res[(main, VAL_R)]
        if tokens < NORECUR_AFTER * self.cfg.total_tokens:
            self.norecur_streak = 0
            return
        self.norecur_streak = self.norecur_streak + 1 if b1 - b4 < NORECUR_REL * b4 else 0
        if self.norecur_streak >= 2 and not self.norecur_alerted:
            self.norecur_alerted = True
            if (self.dir / "ALERT_NORECUR").exists():
                return  # written by an attempt killed before its next checkpoint
            with open(self.dir / "ALERT_NORECUR", "a") as f:
                f.write(f"step {self.step}: {main} bpn(r=1) {b1:.4f} - bpn(r=4) {b4:.4f} < "
                        f"{NORECUR_REL:.0%} of bpn(r=4) in two consecutive slow evaluations\n")

    # -------------------------------------------------------- regimes

    def run_wsd(self) -> None:
        cfg, total = self.cfg, self.total_steps
        dstart = decay_start_step(total, cfg.decay_frac)
        while self.step < total:
            if cfg.keep_decay_start and self.step == dstart and not (self.ckpt_dir / "decay_start.pt").exists():
                self.save_full("decay_start.pt")
            s = self.step
            phase = "warmup" if s < cfg.warmup_steps else "decay" if s >= dstart else "stable"
            self.train_step(wsd_lr(s, total, cfg.warmup_steps, cfg.lr, cfg.decay_frac), phase)
            self.step += 1
            if cfg.val_sets and self.step % cfg.eval_every_steps == 0 and self.step < total:
                n = self.step // cfg.eval_every_steps
                self.validate_wsd("slow" if n % cfg.slow_eval_every == 0 else "fast")
            if self.step % cfg.ckpt_every == 0:
                self.save_full("last.pt")
        if cfg.val_sets:
            self.validate_wsd("final")  # P20
        self.save_weights("final.pt")

    def run_branches(self) -> None:
        cfg = self.cfg
        while True:
            if not self.in_branch:
                if self.stopped or self.b_index >= len(self.b_steps):
                    return
                if self.step == self.b_steps[self.b_index]:
                    self.save_full("branch_base.pt")
                    self.in_branch, self.b_inner = True, 0
                    continue
                self.train_step(branch_lr(self.step, None, 0, cfg.warmup_steps, cfg.lr), "const")
                self.step += 1
                if self.step % cfg.ckpt_every == 0:
                    self.save_full("last.pt")
                continue
            b, L = self.b_steps[self.b_index], self.b_lens[self.b_index]
            if self.b_inner < L:
                s = b + self.b_inner
                self.train_step(branch_lr(s, b, L, cfg.warmup_steps, cfg.lr),
                                f"branch{cfg.branch_epochs[self.b_index]:g}")
                self.b_inner += 1
                if self.b_inner < L and (s + 1) % cfg.ckpt_every == 0:
                    self.save_full("last.pt")
                continue
            self.end_branch(b, L)

    def end_branch(self, b: int, L: int) -> None:
        cfg = self.cfg
        b_epoch = cfg.branch_epochs[self.b_index]
        stride = cfg.seq_len // 2  # 1024 at seq_len 2048 (PLAN §8.1)
        r = VAL_R if self.looped else None
        tokens = (b + L) * self.tokens_per_step
        vals = {}
        for name in cfg.val_sets:
            vals[name] = self._bpn(self.val[name], r, stride)
            self.logs["val"].row(step=b + L, tokens=tokens, phase=f"branch{b_epoch:g}", set=name, r=r,
                                 stride=stride, bpn=vals[name])
        train_bpn = self._bpn(self.train_subset, r, stride) if self.train_subset is not None else None
        v = vals[cfg.val_sets[0]]
        self.logs["branches"].row(b_epoch=b_epoch, b_step=b, branch_len=L, val_bpn=v, train_bpn=train_bpn,
                                  tokens_seen=tokens)
        prev = self.best_bpn
        if prev is None or v < prev:
            self.save_weights("best.pt")
            self.best_bpn = v
        self.stopped = prev is not None and v > prev * (1 + cfg.branch_tol)
        self.b_index += 1
        self.in_branch, self.b_inner = False, 0
        if self.stopped or self.b_index >= len(self.b_steps):
            return
        base = torch.load(self.ckpt_dir / "branch_base.pt", map_location="cpu", weights_only=True)
        self._restore(base, protocol=False)
        self._new_iter(self.step)
        _set_rng_state(base["rng"])
        self.save_full("last.pt")

    def finish(self) -> dict:
        out = self.summary("DONE")
        (self.dir / "DONE").write_text(json.dumps(out) + "\n")  # before deleting last.pt: never neither
        for name in ("last.pt", "branch_base.pt"):
            (self.ckpt_dir / name).unlink(missing_ok=True)
        return out

    def summary(self, status: str) -> dict:
        return {"status": status, "exit_code": EXIT_CODES.get(status), "step": self.position(),
                "tokens": self.position() * self.tokens_per_step, "best_bpn": self.best_bpn,
                "steps_per_epoch": self.spe}

    def close(self) -> None:
        self.close_iter()
        if self.gpu is not None:
            self.gpu.halt.set()
            self.gpu.join(timeout=5)
        for log in self.logs.values():
            log.close()


def train(cfg: RunConfig, run_dir: Path, device=None, _stop_after: int | None = None) -> dict:
    """Train (or resume) the run in ``run_dir``. Returns a summary with ``status`` (DONE, DIVERGED, SPIKE,
    DISKFULL) and ``exit_code`` (0, 3, 3, 4). ``_stop_after`` (tests) simulates a kill after that many optimizer
    steps in this call: status KILLED, nothing else written."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    for mark in ("DONE", "DIVERGED", "SPIKE"):
        if (run_dir / mark).exists():
            return {"status": mark, "exit_code": EXIT_CODES[mark], "note": "already marked, not trained"}
    (run_dir / "DISKFULL").unlink(missing_ok=True)
    validate(cfg)
    torch.set_float32_matmul_precision("high")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    run = _Run(cfg, run_dir, device, _stop_after)
    try:
        run.setup()
        run.start()
        if cfg.regime in WSD_REGIMES:
            run.run_wsd()
        else:
            run.run_branches()
        return run.finish()
    except _Killed:
        return {"status": "KILLED", "exit_code": None, "step": run.position()}
    except _Stop as e:
        (run_dir / e.status).write_text(e.msg + "\n")
        return {**run.summary(e.status), "reason": e.msg}
    finally:
        run.close()
