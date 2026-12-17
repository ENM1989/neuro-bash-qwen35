"""Configuration schemas for Qwen 3.5 neuroevolution and NL2SH-ALFA benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert Linux shell assistant. Given a natural language task, "
    "respond with ONLY a single executable GNU/Linux Bash command. "
    "Do not include explanations, markdown code fences, comments, or leading '$' prompts."
)


class ModelConfig(BaseModel):
    """Configuration for loading and querying a small Qwen 3.5 model."""

    model_id: str = "Qwen/Qwen3.5-0.8B"
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    max_new_tokens: int = Field(default=64, ge=8, le=512)
    batch_size: int = Field(default=16, ge=1, le=256)
    enable_thinking: bool = False
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    trust_remote_code: bool = False


class EvolutionConfig(BaseModel):
    """Hyperparameters for Antithetic LoRA-ES and EGGROLL neuroevolution."""

    strategy: Literal["lora_es", "eggroll"] = "lora_es"
    generations: int = Field(default=60, ge=1)
    population_size: int = Field(default=24, ge=2)
    train_batch_size: int = Field(default=24, ge=1)
    sigma: float = Field(default=1e-3, gt=0.0)
    lr: float = Field(default=2e-4, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    beta1: float = Field(default=0.9, ge=0.0, lt=1.0)
    beta2: float = Field(default=0.999, ge=0.0, lt=1.0)
    adam_eps: float = Field(default=1e-8, gt=0.0)
    lora_r: int = Field(default=8, ge=1)
    lora_alpha: int = Field(default=16, ge=1)
    eggroll_rank: int = Field(default=4, ge=1)
    fitness_shaping: Literal["pair_zscore", "centered_rank", "zscore"] = "pair_zscore"
    ref_prob_weight: float = Field(default=0.20, ge=0.0, le=0.5)
    batch_overlap: float = Field(default=0.5, ge=0.0, lt=1.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    lr_min_ratio: float = Field(default=0.1, gt=0.0, le=1.0)
    adapt_sigma: bool = True
    sigma_min: float = Field(default=2e-4, gt=0.0)
    sigma_max: float = Field(default=5e-3, gt=0.0)
    eval_every: int = Field(default=5, ge=1)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_even_population(self) -> EvolutionConfig:
        if self.population_size % 2 != 0:
            raise ValueError(
                f"population_size must be even for antithetic sampling, got {self.population_size}"
            )
        return self


class BenchmarkConfig(BaseModel):
    """Configuration for loading and scoring NL2SH-ALFA."""

    dataset_id: str = "westenfelder/NL2SH-ALFA"
    val_size: int = Field(default=150, ge=10)
    test_limit: int | None = Field(default=None, ge=1)
    sandbox_timeout_sec: float = Field(default=3.0, gt=0.1)
    enable_sandbox: bool = False
    bootstrap_samples: int = Field(default=1000, ge=100)
    seed: int = 42


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    model: ModelConfig = Field(default_factory=ModelConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    output_dir: str = "runs/default"
    run_name: str = "qwen35_lora_es"

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> ExperimentConfig:
        raw = Path(path).read_text(encoding="utf-8")
        return cls.model_validate(json.loads(raw))
