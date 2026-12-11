"""Huginn-style recurrence-depth sampler for the Lr arm (PLAN §6.3)."""
import copy
import math

import numpy as np


class DepthSampler:
    """r = min(cap, 1 + Poisson(e^tau)), tau ~ N(ln(mean - 1) - sigma^2 / 2, sigma).

    Uses its own seeded RNG, independent of torch, so it can be sampled outside compiled code
    and checkpointed with ``state_dict`` / ``load_state_dict``.
    """

    def __init__(self, mean: float = 4.0, sigma: float = 0.5, cap: int = 12, seed: int = 0):
        if mean <= 1:
            raise ValueError(f"mean must be > 1, got {mean}")
        self.mean, self.sigma, self.cap = float(mean), float(sigma), int(cap)
        self.mu = math.log(self.mean - 1) - self.sigma ** 2 / 2
        self.rng = np.random.default_rng(seed)

    def sample(self) -> int:
        tau = self.rng.normal(self.mu, self.sigma)
        return int(min(self.cap, 1 + self.rng.poisson(math.exp(tau))))

    def state_dict(self) -> dict:
        return {"mean": self.mean, "sigma": self.sigma, "cap": self.cap,
                "rng": copy.deepcopy(self.rng.bit_generator.state)}

    def load_state_dict(self, state: dict) -> None:
        self.mean, self.sigma, self.cap = float(state["mean"]), float(state["sigma"]), int(state["cap"])
        self.mu = math.log(self.mean - 1) - self.sigma ** 2 / 2
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])
