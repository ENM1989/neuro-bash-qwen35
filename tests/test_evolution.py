"""CPU integration tests for LoRAES, EggrollES, layer discovery, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from neuro_bash.config import EvolutionConfig
from neuro_bash.dataset import BashTask
from neuro_bash.evolution.base import pair_zscore_weights
from neuro_bash.evolution.eggroll import EggrollES
from neuro_bash.evolution.lora_es import LoRAES
from neuro_bash.model import discover_text_linear_full_names, discover_text_linear_modules


class _DummyVisionAndTextModel(nn.Module):
    """Toy multimodal-like model verifying vision exclusion and neuroevolution convergence."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, dim)
        self.model.q_proj = nn.Linear(dim, dim, bias=False)
        self.model.v_proj = nn.Linear(dim, dim, bias=False)
        self.visual = nn.Module()
        self.visual.patch_proj = nn.Linear(dim, dim, bias=False)
        self.lm_head = nn.Linear(dim, dim, bias=False)
        self.config = type("Cfg", (), {"model_type": "qwen3_5", "tie_word_embeddings": False})()

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}

    def forward(
        self,
        x: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        inp = x if x is not None else input_ids
        assert inp is not None
        return self.model.v_proj(torch.tanh(self.model.q_proj(inp)))


def _make_dummy_tasks(n: int = 4) -> list[BashTask]:
    return [BashTask(task_id=i, nl=f"task {i}", refs=["ls"]) for i in range(n)]


def test_discover_text_linear_modules_excludes_vision_and_head() -> None:
    model = _DummyVisionAndTextModel()
    leaf_names = discover_text_linear_modules(model)
    full_names = discover_text_linear_full_names(model)
    assert leaf_names == ["q_proj", "v_proj"]
    assert full_names == ["model.q_proj", "model.v_proj"]


def test_lora_es_determinism_no_drift_and_convergence(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _DummyVisionAndTextModel(dim=8)
    cfg = EvolutionConfig(
        strategy="lora_es",
        generations=15,
        population_size=12,
        sigma=0.05,
        lr=0.1,
        lora_r=4,
        lora_alpha=8,
        seed=123,
    )
    es = LoRAES(model, cfg)
    es.attach()

    # Vision layers must NOT have LoRA parameters attached
    assert not any("visual" in k or "patch_proj" in k for k in es.master_params)
    assert es.trainable_parameter_count() > 0

    # Zero-drift perturbation & restore check
    snapshot_before = {k: v.clone() for k, v in es.master_params.items()}
    es._apply_seed_perturbation(999, +0.05)
    es._apply_seed_perturbation(999, -0.05)
    es._sync_master_to_model()
    for name, param in es.param_refs.items():
        assert torch.allclose(param.data.float(), snapshot_before[name], atol=1e-6)

    # Non-differentiable binary threshold + negative distance reward
    x_in = torch.ones(4, 8)
    target = torch.full((4, 8), 0.75)

    def eval_fn(tasks) -> tuple[float, dict[str, float]]:
        out = es.model(x_in)
        err = (out - target).abs().mean().item()
        fitness = -err + (0.25 if err < 0.5 else 0.0)
        return float(fitness), {"ast_f1": max(0.0, 1.0 - err), "syntax_valid": 1.0}

    init_fit, _ = eval_fn(_make_dummy_tasks())
    for gen in range(1, 16):
        stats = es.step(_make_dummy_tasks(), eval_fn, generation=gen)
        es.record_validation(stats.mean_fitness)

    final_fit, _ = eval_fn(_make_dummy_tasks())
    assert final_fit > init_fit + 0.15

    ckpt = es.save_checkpoint(tmp_path / "lora_ckpt.pt", generation=15)
    es2 = LoRAES(_DummyVisionAndTextModel(dim=8), cfg)
    loaded_gen = es2.load_checkpoint(ckpt)
    assert loaded_gen == 15
    for k in es.master_params:
        assert torch.allclose(es.master_params[k], es2.master_params[k], atol=1e-6)


def test_eggroll_es_determinism_and_convergence(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = _DummyVisionAndTextModel(dim=8)
    cfg = EvolutionConfig(
        strategy="eggroll",
        generations=15,
        population_size=12,
        sigma=0.05,
        lr=0.08,
        eggroll_rank=4,
        seed=77,
    )
    es = EggrollES(model, cfg)
    es.attach()

    assert set(es.param_refs.keys()) == {"model.q_proj.weight", "model.v_proj.weight"}

    x_in = torch.ones(4, 8)
    target = torch.full((4, 8), -0.6)

    def eval_fn(tasks) -> tuple[float, dict[str, float]]:
        out = es.model(x_in)
        err = (out - target).abs().mean().item()
        return float(-err), {"ast_f1": max(0.0, 1.0 - err), "syntax_valid": 1.0}

    init_fit, _ = eval_fn(_make_dummy_tasks())
    for gen in range(1, 16):
        stats = es.step(_make_dummy_tasks(), eval_fn, generation=gen)
        es.record_validation(stats.mean_fitness)

    final_fit, _ = eval_fn(_make_dummy_tasks())
    assert final_fit > init_fit + 0.15

    ckpt = es.save_checkpoint(tmp_path / "eggroll_ckpt.pt", generation=15)
    es2 = EggrollES(_DummyVisionAndTextModel(dim=8), cfg)
    loaded_gen = es2.load_checkpoint(ckpt)
    assert loaded_gen == 15
    for k in es.delta_params:
        assert torch.allclose(es.delta_params[k], es2.delta_params[k], atol=1e-6)


def test_pair_zscore_and_zero_signal_skip_and_adapt_sigma() -> None:
    base_scores = [0.4, 0.2, 0.1, 0.5, 0.9, 0.9]
    shifted = [s + 10.0 for s in base_scores]
    w1 = pair_zscore_weights(base_scores)
    w2 = pair_zscore_weights(shifted)
    assert np.allclose(w1, w2)
    assert w1[0] > 0.0 and w1[1] < 0.0 and w1[2] == 0.0
    assert np.allclose(pair_zscore_weights([0.5, 0.5, 0.5, 0.5]), 0.0)

    # Zero-signal batch must leave master weights untouched and increase sigma
    torch.manual_seed(0)
    model = _DummyVisionAndTextModel(dim=8)
    cfg = EvolutionConfig(
        strategy="lora_es",
        generations=10,
        population_size=8,
        sigma=1e-3,
        lr=1e-3,
        adapt_sigma=True,
        sigma_max=5e-3,
    )
    es = LoRAES(model, cfg)
    es.attach()
    before = {k: v.clone() for k, v in es.master_params.items()}
    stats = es.step(
        _make_dummy_tasks(),
        lambda _tasks: (0.42, {"ast_f1": 0.5, "syntax_valid": 1.0}),
        generation=1,
    )
    assert stats.skipped_update is True
    assert stats.update_norm == 0.0
    assert stats.center_fitness == 0.42
    assert es.current_sigma > cfg.sigma
    assert es.current_sigma <= cfg.sigma_max
    for k, tensor in es.master_params.items():
        assert torch.equal(tensor, before[k])
