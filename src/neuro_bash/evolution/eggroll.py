"""EGGROLL: Low-rank full-layer Evolution Strategies without PEFT wrappers."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neuro_bash.config import EvolutionConfig
from neuro_bash.dataset import BashTask
from neuro_bash.evolution.base import (
    AdamState,
    EvalBatchFn,
    EvolutionStrategy,
    GenerationStats,
    adapt_sigma_value,
    cosine_anneal_lr,
    pair_zscore_weights,
    shape_fitness,
)
from neuro_bash.model import discover_text_linear_full_names


class EggrollES(EvolutionStrategy):
    """Antithetic EGGROLL (low-rank U @ V^T perturbations on 2D linear projections)."""

    def __init__(self, model: nn.Module, config: EvolutionConfig) -> None:
        self.model = model
        self.config = config
        self.param_refs: dict[str, nn.Parameter] = {}
        self.base_weights: dict[str, torch.Tensor] = {}
        self.delta_params: dict[str, torch.Tensor] = {}
        self.best_delta_params: dict[str, torch.Tensor] | None = None
        self.best_val_score: float = float("-inf")
        self.adam: AdamState | None = None
        self.current_sigma: float = config.sigma
        self._rng = np.random.default_rng(config.seed)

    def attach(self) -> None:
        """Freeze base model and initialize float32 cumulative deltas on text linear layers."""
        if self.param_refs:
            return
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        target_layer_names = set(discover_text_linear_full_names(self.model))
        if not target_layer_names:
            raise ValueError("No eligible text nn.Linear layers found for EggrollES")

        module_map = dict(self.model.named_modules())
        for full_name in sorted(target_layer_names):
            mod = module_map[full_name]
            weight = getattr(mod, "weight", None)
            if isinstance(weight, nn.Parameter) and weight.ndim == 2:
                key = f"{full_name}.weight"
                self.param_refs[key] = weight
                self.base_weights[key] = weight.detach().clone()
                self.delta_params[key] = torch.zeros_like(weight, dtype=torch.float32)

        if not self.param_refs:
            raise RuntimeError("No 2D linear weights discovered for EggrollES")

        self.adam = AdamState(
            self.delta_params,
            lr=self.config.lr,
            beta1=self.config.beta1,
            beta2=self.config.beta2,
            eps=self.config.adam_eps,
            weight_decay=self.config.weight_decay,
        )

    def trainable_parameter_count(self) -> int:
        return sum(t.numel() for t in self.delta_params.values())

    def _low_rank_perturbation(
        self,
        seed: int,
        layer_idx: int,
        shape: tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """Generate unit-RMS rank-k matrix E normalized to constant scale."""
        d_out, d_in = shape
        rank = min(self.config.eggroll_rank, d_out, d_in)
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + layer_idx * 10007)
        u = torch.randn((d_out, rank), generator=gen, device=device, dtype=torch.float32)
        v = torch.randn((d_in, rank), generator=gen, device=device, dtype=torch.float32)
        mat = (u @ v.T) / math.sqrt(float(rank))
        rms = mat.pow(2).mean().sqrt().clamp_min(1e-8)
        return mat / rms

    @torch.no_grad()
    def _sync_delta_to_model(self) -> None:
        for name, param in self.param_refs.items():
            updated = self.base_weights[name].to(dtype=torch.float32) + self.delta_params[name]
            param.data.copy_(updated.to(dtype=param.dtype))

    @torch.no_grad()
    def _apply_seed_perturbation(self, seed: int, scale: float) -> None:
        for idx, (name, param) in enumerate(self.param_refs.items()):
            delta = self.delta_params[name]
            d_out, d_in = delta.shape
            eps = self._low_rank_perturbation(seed, idx, (d_out, d_in), delta.device)
            updated = self.base_weights[name].to(dtype=torch.float32) + delta + scale * eps
            param.data.copy_(updated.to(dtype=param.dtype))

    @torch.no_grad()
    def step(
        self,
        tasks: Sequence[BashTask],
        eval_fn: EvalBatchFn,
        generation: int,
    ) -> GenerationStats:
        if not self.param_refs or self.adam is None:
            raise RuntimeError("Call attach() before step()")

        t0 = time.perf_counter()
        self._sync_delta_to_model()
        center_fitness, _ = eval_fn(tasks)

        sigma = self.current_sigma
        num_pairs = self.config.population_size // 2
        seeds = self._rng.integers(0, 2**31 - 1, size=num_pairs, dtype=np.int64)

        all_fitness: list[float] = []
        ast_scores: list[float] = []
        syntax_scores: list[float] = []

        for seed in seeds:
            self._apply_seed_perturbation(int(seed), +sigma)
            fit_pos, metrics_pos = eval_fn(tasks)
            all_fitness.append(fit_pos)
            ast_scores.append(metrics_pos.get("ast_f1", 0.0))
            syntax_scores.append(metrics_pos.get("syntax_valid", 0.0))

            self._apply_seed_perturbation(int(seed), -sigma)
            fit_neg, metrics_neg = eval_fn(tasks)
            all_fitness.append(fit_neg)
            ast_scores.append(metrics_neg.get("ast_f1", 0.0))
            syntax_scores.append(metrics_neg.get("syntax_valid", 0.0))

        self._sync_delta_to_model()

        fit_arr = np.asarray(all_fitness, dtype=np.float64)
        std_fitness = float(fit_arr.std())
        effective_lr = cosine_anneal_lr(
            self.config.lr,
            self.config.lr_min_ratio,
            generation,
            self.config.generations,
        )

        skipped_update = False
        update_norm = 0.0
        if std_fitness < 1e-8:
            skipped_update = True
        else:
            grad_est: dict[str, torch.Tensor] = {
                name: torch.zeros_like(delta, dtype=torch.float32)
                for name, delta in self.delta_params.items()
            }
            if self.config.fitness_shaping == "pair_zscore":
                pair_weights = pair_zscore_weights(all_fitness)
                norm_denom = float(num_pairs) * sigma
                pair_coeffs = [float(w) / norm_denom for w in pair_weights]
            else:
                shaped = shape_fitness(all_fitness, self.config.fitness_shaping)
                norm_denom = float(self.config.population_size) * sigma
                pair_coeffs = [
                    (float(shaped[2 * p]) - float(shaped[2 * p + 1])) / norm_denom
                    for p in range(num_pairs)
                ]

            if all(abs(c) < 1e-12 for c in pair_coeffs):
                skipped_update = True
            else:
                for pair_idx, seed in enumerate(seeds):
                    weight = pair_coeffs[pair_idx]
                    if abs(weight) < 1e-12:
                        continue
                    for idx, (name, delta) in enumerate(self.delta_params.items()):
                        d_out, d_in = delta.shape
                        eps = self._low_rank_perturbation(int(seed), idx, (d_out, d_in), delta.device)
                        grad_est[name].add_(eps, alpha=weight)

                update_norm = self.adam.step_ascent(
                    self.delta_params,
                    grad_est,
                    max_grad_norm=self.config.max_grad_norm,
                    lr_override=effective_lr,
                )
                if update_norm == 0.0:
                    skipped_update = True
                else:
                    self._sync_delta_to_model()

        if self.config.adapt_sigma:
            self.current_sigma = adapt_sigma_value(
                self.current_sigma,
                std_fitness,
                self.config.sigma_min,
                self.config.sigma_max,
            )

        elapsed = time.perf_counter() - t0
        return GenerationStats(
            generation=generation,
            mean_fitness=float(fit_arr.mean()),
            max_fitness=float(fit_arr.max()),
            min_fitness=float(fit_arr.min()),
            std_fitness=std_fitness,
            mean_ast_f1=float(np.mean(ast_scores)),
            mean_syntax_valid=float(np.mean(syntax_scores)),
            update_norm=update_norm,
            elapsed_sec=elapsed,
            center_fitness=float(center_fitness),
            sigma=float(sigma),
            lr=float(effective_lr),
            skipped_update=skipped_update,
        )

    def record_validation(self, val_score: float) -> bool:
        if val_score > self.best_val_score:
            self.best_val_score = val_score
            self.best_delta_params = {
                k: v.detach().clone().cpu() for k, v in self.delta_params.items()
            }
            return True
        return False

    @torch.no_grad()
    def restore_best(self) -> bool:
        if self.best_delta_params is None:
            return False
        for k, best_cpu in self.best_delta_params.items():
            self.delta_params[k].copy_(best_cpu.to(device=self.delta_params[k].device))
        self._sync_delta_to_model()
        return True

    def save_checkpoint(self, path: str | Path, generation: int, extra: dict | None = None) -> Path:
        if self.adam is None:
            raise RuntimeError("Call attach() before save_checkpoint()")
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "strategy": "eggroll",
            "generation": generation,
            "best_val_score": self.best_val_score,
            "current_sigma": self.current_sigma,
            "delta_params": {k: v.detach().cpu() for k, v in self.delta_params.items()},
            "best_delta_params": self.best_delta_params,
            "adam_state": self.adam.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @torch.no_grad()
    def load_checkpoint(self, path: str | Path) -> int:
        if not self.param_refs or self.adam is None:
            self.attach()
        assert self.adam is not None
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.best_val_score = float(payload.get("best_val_score", float("-inf")))
        self.current_sigma = float(payload.get("current_sigma", self.config.sigma))
        loaded_delta = payload["delta_params"]
        device_map = {k: v.device for k, v in self.delta_params.items()}
        for k, tensor in loaded_delta.items():
            self.delta_params[k].copy_(tensor.to(device=device_map[k], dtype=torch.float32))
        self.best_delta_params = payload.get("best_delta_params")
        self.adam.load_state_dict(payload["adam_state"], device_map=device_map)
        self._sync_delta_to_model()
        return int(payload.get("generation", 0))
