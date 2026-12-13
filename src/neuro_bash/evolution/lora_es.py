"""Antithetic LoRA Evolution Strategies (OpenAI-ES) with float32 master & seed replay."""

from __future__ import annotations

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
    shape_fitness,
)
from neuro_bash.model import discover_text_linear_modules, discover_vision_exclude_regex


class LoRAES(EvolutionStrategy):
    """Zero-extra-VRAM Antithetic LoRA Evolution Strategies with float32 master weights."""

    def __init__(self, model: nn.Module, config: EvolutionConfig) -> None:
        self.base_model = model
        self.config = config
        self.peft_model: nn.Module | None = None
        self.param_refs: dict[str, nn.Parameter] = {}
        self.master_params: dict[str, torch.Tensor] = {}
        self.best_master_params: dict[str, torch.Tensor] | None = None
        self.best_val_score: float = float("-inf")
        self.adam: AdamState | None = None
        self._rng = np.random.default_rng(config.seed)

    @property
    def model(self) -> nn.Module:
        return self.peft_model if self.peft_model is not None else self.base_model

    def attach(self) -> None:
        """Attach PEFT LoRA exclusively to language-model linear layers and cache float32 master."""
        if self.peft_model is not None:
            return

        from peft import LoraConfig, get_peft_model

        target_modules = discover_text_linear_modules(self.base_model)
        if not target_modules:
            raise ValueError("No eligible text nn.Linear modules found for LoRA attachment")

        exclude_regex = discover_vision_exclude_regex(self.base_model)
        lora_kwargs: dict[str, object] = {
            "r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": 0.0,
            "target_modules": target_modules,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }
        if exclude_regex is not None:
            lora_kwargs["exclude_modules"] = exclude_regex

        try:
            lora_cfg = LoraConfig(**lora_kwargs)
        except TypeError:
            lora_kwargs.pop("exclude_modules", None)
            lora_cfg = LoraConfig(**lora_kwargs)

        peft_model = get_peft_model(self.base_model, lora_cfg)
        peft_model.eval()
        for p in peft_model.parameters():
            p.requires_grad_(False)

        self.peft_model = peft_model
        self.param_refs = {}
        self.master_params = {}
        for name, param in peft_model.named_parameters():
            if "lora_" in name:
                # Guard against vision modules even if older peft ignored exclude_modules
                lowered = name.lower()
                if any(tok in lowered for tok in ("vision", "visual", "merger", "mm_projector")):
                    continue
                self.param_refs[name] = param
                self.master_params[name] = param.detach().clone().to(dtype=torch.float32)

        if not self.param_refs:
            raise RuntimeError("No LoRA parameters were created after attaching PEFT")

        self.adam = AdamState(
            self.master_params,
            lr=self.config.lr,
            beta1=self.config.beta1,
            beta2=self.config.beta2,
            eps=self.config.adam_eps,
            weight_decay=self.config.weight_decay,
        )

    def trainable_parameter_count(self) -> int:
        return sum(t.numel() for t in self.master_params.values())

    @torch.no_grad()
    def _sync_master_to_model(self) -> None:
        for name, param in self.param_refs.items():
            param.data.copy_(self.master_params[name].to(dtype=param.dtype))

    @torch.no_grad()
    def _apply_seed_perturbation(self, seed: int, scale: float) -> None:
        """Set LoRA params directly from float32 master + scale * eps(seed) without drift."""
        for idx, (name, param) in enumerate(self.param_refs.items()):
            master = self.master_params[name]
            gen = torch.Generator(device=master.device)
            gen.manual_seed(int(seed) + idx * 10007)
            eps = torch.randn(master.shape, generator=gen, device=master.device, dtype=torch.float32)
            perturbed = master + scale * eps
            param.data.copy_(perturbed.to(dtype=param.dtype))

    @torch.no_grad()
    def step(
        self,
        tasks: Sequence[BashTask],
        eval_fn: EvalBatchFn,
        generation: int,
    ) -> GenerationStats:
        if self.peft_model is None or self.adam is None:
            raise RuntimeError("Call attach() before step()")

        t0 = time.perf_counter()
        num_pairs = self.config.population_size // 2
        seeds = self._rng.integers(0, 2**31 - 1, size=num_pairs, dtype=np.int64)

        all_fitness: list[float] = []
        ast_scores: list[float] = []
        syntax_scores: list[float] = []

        for seed in seeds:
            # +sigma perturbation
            self._apply_seed_perturbation(int(seed), +self.config.sigma)
            fit_pos, metrics_pos = eval_fn(tasks)
            all_fitness.append(fit_pos)
            ast_scores.append(metrics_pos.get("ast_f1", 0.0))
            syntax_scores.append(metrics_pos.get("syntax_valid", 0.0))

            # -sigma perturbation
            self._apply_seed_perturbation(int(seed), -self.config.sigma)
            fit_neg, metrics_neg = eval_fn(tasks)
            all_fitness.append(fit_neg)
            ast_scores.append(metrics_neg.get("ast_f1", 0.0))
            syntax_scores.append(metrics_neg.get("syntax_valid", 0.0))

        # Restore exact master before computing update
        self._sync_master_to_model()

        shaped = shape_fitness(all_fitness, self.config.fitness_shaping)
        grad_est: dict[str, torch.Tensor] = {
            name: torch.zeros_like(master, dtype=torch.float32)
            for name, master in self.master_params.items()
        }

        norm_denom = float(self.config.population_size) * self.config.sigma
        for pair_idx, seed in enumerate(seeds):
            u_pos = float(shaped[2 * pair_idx])
            u_neg = float(shaped[2 * pair_idx + 1])
            weight = (u_pos - u_neg) / norm_denom
            if abs(weight) < 1e-12:
                continue
            for idx, (name, master) in enumerate(self.master_params.items()):
                gen = torch.Generator(device=master.device)
                gen.manual_seed(int(seed) + idx * 10007)
                eps = torch.randn(
                    master.shape, generator=gen, device=master.device, dtype=torch.float32
                )
                grad_est[name].add_(eps, alpha=weight)

        update_norm = self.adam.step_ascent(self.master_params, grad_est)
        self._sync_master_to_model()

        elapsed = time.perf_counter() - t0
        fit_arr = np.asarray(all_fitness, dtype=np.float64)
        return GenerationStats(
            generation=generation,
            mean_fitness=float(fit_arr.mean()),
            max_fitness=float(fit_arr.max()),
            min_fitness=float(fit_arr.min()),
            std_fitness=float(fit_arr.std()),
            mean_ast_f1=float(np.mean(ast_scores)),
            mean_syntax_valid=float(np.mean(syntax_scores)),
            update_norm=update_norm,
            elapsed_sec=elapsed,
        )

    def record_validation(self, val_score: float) -> bool:
        if val_score > self.best_val_score:
            self.best_val_score = val_score
            self.best_master_params = {
                k: v.detach().clone().cpu() for k, v in self.master_params.items()
            }
            return True
        return False

    @torch.no_grad()
    def restore_best(self) -> bool:
        if self.best_master_params is None:
            return False
        for k, best_cpu in self.best_master_params.items():
            self.master_params[k].copy_(best_cpu.to(device=self.master_params[k].device))
        self._sync_master_to_model()
        return True

    def save_checkpoint(self, path: str | Path, generation: int, extra: dict | None = None) -> Path:
        if self.adam is None:
            raise RuntimeError("Call attach() before save_checkpoint()")
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "strategy": "lora_es",
            "generation": generation,
            "best_val_score": self.best_val_score,
            "master_params": {k: v.detach().cpu() for k, v in self.master_params.items()},
            "best_master_params": self.best_master_params,
            "adam_state": self.adam.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    @torch.no_grad()
    def load_checkpoint(self, path: str | Path) -> int:
        if self.peft_model is None or self.adam is None:
            self.attach()
        assert self.adam is not None
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.best_val_score = float(payload.get("best_val_score", float("-inf")))
        loaded_master = payload["master_params"]
        device_map = {k: v.device for k, v in self.master_params.items()}
        for k, tensor in loaded_master.items():
            self.master_params[k].copy_(tensor.to(device=device_map[k], dtype=torch.float32))
        self.best_master_params = payload.get("best_master_params")
        self.adam.load_state_dict(payload["adam_state"], device_map=device_map)
        self._sync_master_to_model()
        return int(payload.get("generation", 0))
