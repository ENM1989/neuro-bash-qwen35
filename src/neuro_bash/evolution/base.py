"""Base interfaces, fitness shaping, and float32 AdamW state for Evolution Strategies."""

from __future__ import annotations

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
    ) -> float:
        """Apply one AdamW ascent step to maximize fitness; returns update L2 norm."""
        self.step_count += 1
        bias_corr1 = 1.0 - (self.beta1 ** self.step_count)
        bias_corr2 = 1.0 - (self.beta2 ** self.step_count)

        total_sq_norm = 0.0
        for name, param in params.items():
            g = grads[name]
            m = self.m[name]
            v = self.v[name]

            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)

            m_hat = m / bias_corr1
            v_hat = v / bias_corr2

            if self.weight_decay > 0.0:
                param.mul_(1.0 - self.lr * self.weight_decay)

            delta = (self.lr * m_hat) / (v_hat.sqrt() + self.eps)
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
