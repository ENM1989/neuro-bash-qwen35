"""Base interfaces, fitness shaping, and float32 AdamW state for Evolution Strategies."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from neuro_bash.dataset import BashTask


def centered_rank_transform(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """OpenAI-ES centered rank fitness shaping mapped to [-0.5, 0.5]."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n <= 1:
        return np.zeros_like(arr)
    # Average ranks handle ties symmetrically
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_vals = arr[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks / (n - 1) - 0.5


def zscore_transform(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Standardize fitness scores to zero mean and unit variance."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr)
    std = float(arr.std())
    if std < 1e-8:
        return np.zeros_like(arr)
    return (arr - float(arr.mean())) / std


def pair_zscore_weights(all_fitness: Sequence[float] | np.ndarray, clip: float = 3.0) -> np.ndarray:
    """Compute baseline-invariant, outlier-clipped antithetic pair weights from [f0+, f0-, ...]."""
    arr = np.asarray(all_fitness, dtype=np.float64)
    if arr.size < 2:
        return np.zeros(0, dtype=np.float64)
    diffs = arr[0::2] - arr[1::2]
    if diffs.size == 0 or float(np.max(np.abs(diffs))) < 1e-8:
        return np.zeros_like(diffs)
    rms = float(np.sqrt(np.mean(diffs ** 2))) + 1e-8
    return np.clip(diffs / rms, -clip, clip)


def cosine_anneal_lr(
    base_lr: float,
    min_ratio: float,
    generation: int,
    total_generations: int,
) -> float:
    """Cosine-anneal ES learning rate from `base_lr` down to `base_lr * min_ratio`."""
    if total_generations <= 1:
        return base_lr
    progress = min(1.0, max(0.0, (generation - 1) / float(total_generations - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(base_lr * (min_ratio + (1.0 - min_ratio) * cosine))


def adapt_sigma_value(
    sigma: float,
    std_fitness: float,
    sigma_min: float,
    sigma_max: float,
) -> float:
    """Adapt perturbation scale based on population fitness spread."""
    if std_fitness < 1e-5:
        return float(min(sigma_max, sigma * 1.15))
    if std_fitness > 0.08:
        return float(max(sigma_min, sigma * 0.90))
    return float(sigma)


def shape_fitness(values: Sequence[float], method: str) -> np.ndarray:
    """Apply configured fitness shaping."""
    if method == "zscore":
        return zscore_transform(values)
    return centered_rank_transform(values)


class AdamState:
    """Lightweight float32 AdamW-style ascent optimizer operating without PyTorch autograd."""

    def __init__(
        self,
        params: dict[str, torch.Tensor],
        lr: float = 5e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0
        self.m: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float32) for k, v in params.items()
        }
        self.v: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v, dtype=torch.float32) for k, v in params.items()
        }

    @torch.no_grad()
    def step_ascent(
        self,
        params: dict[str, torch.Tensor],
        grads: dict[str, torch.Tensor],
        max_grad_norm: float = 1.0,
        lr_override: float | None = None,
    ) -> float:
        """Apply one clipped AdamW ascent step to maximize fitness; returns update L2 norm."""
        grad_sq_norm = sum(float(g.pow(2).sum().item()) for g in grads.values())
        grad_norm = grad_sq_norm ** 0.5
        if grad_norm < 1e-12:
            return 0.0

        clip_coef = min(1.0, max_grad_norm / (grad_norm + 1e-12)) if max_grad_norm > 0.0 else 1.0
        lr = self.lr if lr_override is None else lr_override

        self.step_count += 1
        bias_corr1 = 1.0 - (self.beta1 ** self.step_count)
        bias_corr2 = 1.0 - (self.beta2 ** self.step_count)

        total_sq_norm = 0.0
        for name, param in params.items():
            g = grads[name] * clip_coef if clip_coef < 1.0 else grads[name]
            m = self.m[name]
            v = self.v[name]

            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)

            m_hat = m / bias_corr1
            v_hat = v / bias_corr2

            if self.weight_decay > 0.0:
                param.mul_(1.0 - lr * self.weight_decay)

            delta = (lr * m_hat) / (v_hat.sqrt() + self.eps)
            param.add_(delta)
            total_sq_norm += float(delta.pow(2).sum().item())

        return float(total_sq_norm ** 0.5)

    def state_dict(self) -> dict[str, object]:
        return {
            "lr": self.lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "step_count": self.step_count,
            "m": {k: t.detach().cpu() for k, t in self.m.items()},
            "v": {k: t.detach().cpu() for k, t in self.v.items()},
        }

    def load_state_dict(self, state: dict[str, object], device_map: dict[str, torch.device]) -> None:
        self.step_count = int(state["step_count"])  # type: ignore[arg-type]
        m_loaded = state["m"]  # type: ignore[assignment]
        v_loaded = state["v"]  # type: ignore[assignment]
        for k in self.m:
            dev = device_map[k]
            self.m[k] = m_loaded[k].to(device=dev, dtype=torch.float32)  # type: ignore[index]
            self.v[k] = v_loaded[k].to(device=dev, dtype=torch.float32)  # type: ignore[index]


@dataclass
class GenerationStats:
    """Telemetry recorded at the end of one evolutionary generation."""

    generation: int
    mean_fitness: float
    max_fitness: float
    min_fitness: float
    std_fitness: float
    mean_ast_f1: float
    mean_syntax_valid: float
    update_norm: float
    elapsed_sec: float
    center_fitness: float = 0.0
    sigma: float = 0.0
    lr: float = 0.0
    skipped_update: bool = False


EvalBatchFn = Callable[[Sequence[BashTask]], tuple[float, dict[str, float]]]


class EvolutionStrategy(ABC):
    """Abstract interface for backpropagation-free LLM neuroevolution strategies."""

    @abstractmethod
    def attach(self) -> None:
        """Prepare model parameters/adapters for evolutionary updates."""

    @abstractmethod
    def trainable_parameter_count(self) -> int:
        """Return total number of evolved scalar parameters."""

    @abstractmethod
    def step(
        self,
        tasks: Sequence[BashTask],
        eval_fn: EvalBatchFn,
        generation: int,
    ) -> GenerationStats:
        """Execute one antithetic ES generation and update master parameters."""

    @abstractmethod
    def record_validation(self, val_score: float) -> bool:
        """Track validation elitism; return True if a new best score was achieved."""

    @abstractmethod
    def restore_best(self) -> bool:
        """Restore best validation parameters if recorded; return True if restored."""

    @abstractmethod
    def save_checkpoint(self, path: str | Path, generation: int, extra: dict | None = None) -> Path:
        """Persist master parameters, optimizer state, and best snapshot."""

    @abstractmethod
    def load_checkpoint(self, path: str | Path) -> int:
        """Restore state from checkpoint and return the saved generation number."""
