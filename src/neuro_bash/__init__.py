"""Neuro-Bash: Neuroevolutionary fine-tuning of Qwen 3.5 for Linux command generation."""

from neuro_bash.config import (
    BenchmarkConfig,
    EvolutionConfig,
    ExperimentConfig,
    ModelConfig,
)
from neuro_bash.model import (
    GenerationOutput,
    QwenBashGenerator,
    discover_text_linear_full_names,
    discover_text_linear_modules,
    extract_bash_command,
)

__version__ = "0.1.0"

__all__ = [
    "BenchmarkConfig",
    "EvolutionConfig",
    "ExperimentConfig",
    "GenerationOutput",
    "ModelConfig",
    "QwenBashGenerator",
    "__version__",
    "discover_text_linear_full_names",
    "discover_text_linear_modules",
    "extract_bash_command",
]
