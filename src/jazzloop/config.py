"""Run configuration (RunConfig) and YAML loading merged over ``configs/base.yaml`` (PLAN §7)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from . import ROOT
from .model import ModelConfig

BASE_YAML = ROOT / "configs" / "base.yaml"
REGIMES = ("smoke", "sweep", "pre", "ft", "scr")
WSD_REGIMES = ("smoke", "sweep", "pre")
BRANCH_REGIMES = ("ft", "scr")
VAL_SETS = ("aria_val", "pijama_val")
# P18: init_from compares the architecture only; dropout, depth sampling and init knobs may differ.
ARCH_FIELDS = ("arch", "d", "n_heads", "d_ff", "vocab", "ctx", "n_layers", "prelude", "core", "coda",
               "rope_theta", "adapter_init", "core_norm")


@dataclass
class RunConfig:
    # identity
    name: str
    regime: Literal["smoke", "sweep", "pre", "ft", "scr"]
    model: ModelConfig
    # optimization
    lr: float
    warmup_steps: int
    decay_frac: float = 0.2
    weight_decay: float = 0.1
    clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    # duration: total_tokens (smoke, sweep, pre) or branch_epochs (ft, scr)
    total_tokens: int | None = None
    branch_epochs: list[float] | None = None
    branch_frac: float = 0.2
    branch_tol: float = 0.002  # P19
    # batch
    micro_bs: int = 8
    accum: int = 8
    seq_len: int = 2048
    # seeds and data
    data_seed: int = 1234
    model_seed: int = 0
    seed: int = 0
    train_set: Literal["aria", "pijama"] = "aria"
    val_sets: list[str] | None = None  # None -> regime default (see default_val_sets)
    piece_ids: list[int] | None = None
    # initialization
    init_from: str | None = None
    # evaluation
    eval_every_steps: int = 500
    slow_eval_every: int = 4
    train_subset_tokens: int | None = None
    # other
    ckpt_every: int = 1000
    compile: bool = True
    keep_decay_start: bool = False
    final_dtype: Literal["fp32", "bf16"] = "bf16"
    augment: bool = False
    on_diverge: Literal["halve_lr", "drop"] = "drop"
    # locations (relative paths are resolved against the project root) and loader workers
    data_dir: str = "data/corpus"
    tokenizer: str = "data/tokenizer/tsd10ms.json"
    data_workers: int = 8

    def __post_init__(self):
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        self.betas = tuple(float(b) for b in self.betas)
        if self.val_sets is None:
            self.val_sets = default_val_sets(self.regime)
        self.val_sets = list(self.val_sets)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["betas"] = list(self.betas)
        return d


def default_val_sets(regime: str) -> list[str]:
    return ["aria_val", "pijama_val"] if regime in ("sweep", "pre") else ["pijama_val"]


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _read_yaml(path) -> dict:
    d = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a mapping at top level")
    return d


def load_config(path, base=BASE_YAML) -> RunConfig:
    """Run YAML merged over ``base`` (``model`` is merged key by key), then validated."""
    b = _read_yaml(base) if base is not None and Path(base).exists() else {}
    r = _read_yaml(path)
    merged = {**b, **r}
    merged["model"] = {**(b.get("model") or {}), **(r.get("model") or {})}
    merged.setdefault("name", Path(path).stem)
    names = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = sorted(set(merged) - names)
    if unknown:
        raise ValueError(f"{path}: unknown config keys {unknown}")
    mnames = {f.name for f in dataclasses.fields(ModelConfig)}
    unknown = sorted(set(merged["model"]) - mnames)
    if unknown:
        raise ValueError(f"{path}: unknown model keys {unknown}")
    missing = sorted(f.name for f in dataclasses.fields(RunConfig)
                     if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
                     and f.name not in merged)
    if missing:
        raise ValueError(f"{path}: missing required keys {missing}")
    cfg = RunConfig(**merged)
    validate(cfg)
    return cfg


def checkpoint_model_cfg(path) -> dict:
    import torch

    ck = torch.load(resolve_path(path), map_location="cpu", weights_only=True)
    if "model_cfg" not in ck:
        raise ValueError(f"{path}: checkpoint has no model_cfg")
    return ck["model_cfg"]


def check_arch_matches(model: ModelConfig, saved: dict, what: str = "init_from") -> None:
    diffs = {k: (getattr(model, k), saved.get(k)) for k in ARCH_FIELDS if getattr(model, k) != saved.get(k)}
    if diffs:
        raise ValueError(f"{what}: architecture differs from the checkpoint (config, checkpoint): {diffs}")


def validate(cfg: RunConfig) -> None:
    """Raise ValueError if the config is inconsistent (checked before any training)."""
    def need(cond, msg):
        if not cond:
            raise ValueError(f"config {cfg.name!r}: {msg}")

    need(cfg.regime in REGIMES, f"unknown regime {cfg.regime!r}")
    need(cfg.train_set in ("aria", "pijama"), f"unknown train_set {cfg.train_set!r}")
    need(cfg.final_dtype in ("fp32", "bf16"), f"unknown final_dtype {cfg.final_dtype!r}")
    need(cfg.on_diverge in ("halve_lr", "drop"), f"unknown on_diverge {cfg.on_diverge!r}")
    need(cfg.lr > 0 and cfg.warmup_steps >= 0, "lr must be > 0 and warmup_steps >= 0")
    need(cfg.micro_bs > 0 and cfg.accum > 0 and cfg.seq_len > 0, "micro_bs, accum, seq_len must be > 0")
    need(cfg.seq_len <= cfg.model.ctx, f"seq_len {cfg.seq_len} > model ctx {cfg.model.ctx}")
    need(cfg.ckpt_every > 0 and cfg.eval_every_steps > 0 and cfg.slow_eval_every > 0,
         "ckpt_every, eval_every_steps and slow_eval_every must be > 0")
    need(all(v in VAL_SETS for v in cfg.val_sets), f"val_sets must be among {VAL_SETS}, got {cfg.val_sets}")
    need(cfg.piece_ids is None or cfg.train_set == "pijama", "piece_ids only applies to train_set 'pijama'")
    need(not cfg.augment or cfg.train_set == "pijama", "augment only applies to train_set 'pijama'")
    if cfg.regime in WSD_REGIMES:
        need(cfg.total_tokens is not None and cfg.total_tokens > 0, f"{cfg.regime} needs total_tokens > 0")
        need(cfg.branch_epochs is None, f"{cfg.regime} takes no branch_epochs")
        need(cfg.init_from is None, f"{cfg.regime} trains from scratch (no init_from)")
        need(cfg.train_subset_tokens is None, "train_subset_tokens only applies to ft/scr")
        need(0 <= cfg.decay_frac < 1, "decay_frac must be in [0, 1)")
        need(cfg.regime != "pre" or cfg.final_dtype == "fp32", "pre saves final.pt in fp32 (it starts the FT)")
    else:
        b = cfg.branch_epochs
        need(b is not None and len(b) > 0, f"{cfg.regime} needs branch_epochs")
        need(all(x > 0 for x in b) and all(x < y for x, y in zip(b, b[1:])),
             "branch_epochs must be positive and strictly increasing")
        need(cfg.total_tokens is None, f"{cfg.regime} is sized by branch_epochs, not total_tokens")
        need(cfg.train_set == "pijama", f"{cfg.regime} trains on pijama")
        need(not cfg.keep_decay_start, "keep_decay_start only applies to WSD regimes")
        need(len(cfg.val_sets) > 0 and cfg.val_sets[0] == "pijama_val",
             "ft/scr select branches on pijama_val (val_sets[0])")
        need(0 < cfg.branch_frac <= 1, "branch_frac must be in (0, 1]")
        if cfg.regime == "ft":
            need(cfg.init_from is not None, "ft needs init_from")
        else:
            need(cfg.init_from is None, "scr trains from scratch (no init_from)")
    if cfg.init_from is not None:
        p = resolve_path(cfg.init_from)
        need(p.exists(), f"init_from {p} does not exist")
        check_arch_matches(cfg.model, checkpoint_model_cfg(p))
