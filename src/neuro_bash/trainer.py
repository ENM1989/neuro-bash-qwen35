"""End-to-end neuroevolution trainer, validation tracker, and plotting utilities."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from neuro_bash.benchmark import BenchmarkRunner, compare_reports
from neuro_bash.config import ExperimentConfig
from neuro_bash.dataset import BashTask, TaskDatasetBundle
from neuro_bash.evolution.base import EvolutionStrategy
from neuro_bash.evolution.eggroll import EggrollES
from neuro_bash.evolution.lora_es import LoRAES
from neuro_bash.fitness import evaluate_command_fitness
from neuro_bash.model import QwenBashGenerator


def build_strategy(generator: QwenBashGenerator, config: ExperimentConfig) -> EvolutionStrategy:
    """Instantiate and attach the configured neuroevolution strategy."""
    if config.evolution.strategy == "eggroll":
        strategy: EvolutionStrategy = EggrollES(generator.model, config.evolution)
    else:
        strategy = LoRAES(generator.model, config.evolution)
    strategy.attach()
    if isinstance(strategy, LoRAES) and strategy.peft_model is not None:
        generator.model = strategy.peft_model
        generator.model.eval()
    return strategy


class NeuroEvolutionTrainer:
    """Orchestrates baseline evaluation, evolutionary optimization, checkpointing, and plots."""

    def __init__(
        self,
        generator: QwenBashGenerator,
        dataset: TaskDatasetBundle,
        config: ExperimentConfig,
        strategy: EvolutionStrategy | None = None,
    ) -> None:
        self.generator = generator
        self.dataset = dataset
        self.config = config
        self.out_dir = Path(config.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.bench_runner = BenchmarkRunner(config.benchmark)
        self.strategy = strategy if strategy is not None else build_strategy(generator, config)
        self.history: list[dict[str, Any]] = []

    def _eval_batch(self, tasks: Sequence[BashTask]) -> tuple[float, dict[str, float]]:
        prompts = [t.nl for t in tasks]
        outputs = self.generator.generate_batch(prompts)
        ref_weight = self.config.evolution.ref_prob_weight
        ref_probs: list[float] | None = None
        if ref_weight > 0.0 and hasattr(self.generator, "score_reference_probs"):
            refs = [t.primary_ref for t in tasks]
            ref_probs = self.generator.score_reference_probs(prompts, refs)

        fits: list[float] = []
        asts: list[float] = []
        syns: list[float] = []
        for idx, (task, out) in enumerate(zip(tasks, outputs)):
            bd = evaluate_command_fitness(
                raw_output=out.raw_text,
                extracted_cmd=out.command,
                refs=task.refs,
                enable_sandbox=self.config.benchmark.enable_sandbox,
                sandbox_timeout=self.config.benchmark.sandbox_timeout_sec,
            )
            fit = bd.fitness
            if ref_probs is not None and not bd.pred_unsafe:
                fit = (1.0 - ref_weight) * fit + ref_weight * ref_probs[idx]
            fits.append(fit)
            asts.append(bd.ast_f1)
            syns.append(1.0 if bd.syntax_valid else 0.0)
        n = max(1, len(fits))
        return sum(fits) / n, {
            "ast_f1": sum(asts) / n,
            "syntax_valid": sum(syns) / n,
        }

    def run_baseline(self) -> dict[str, Any]:
        """Evaluate the unmodified base model on NL2SH-ALFA test split."""
        baseline_json = self.out_dir / "baseline_report.json"
        baseline_preds = self.out_dir / "predictions_baseline.json"
        report = self.bench_runner.evaluate(self.generator, self.dataset.test, label="baseline")
        self.bench_runner.save_report(report, baseline_json, baseline_preds)
        return report

    def train(self, resume: bool = True) -> list[dict[str, Any]]:
        """Run the neuroevolutionary training loop with validation elitism & checkpointing."""
        self.config.save_json(self.out_dir / "experiment_config.json")
        latest_ckpt = self.out_dir / "latest_checkpoint.pt"
        best_ckpt = self.out_dir / "best_checkpoint.pt"
        history_path = self.out_dir / "history.jsonl"

        start_gen = 1
        if resume and latest_ckpt.exists():
            saved_gen = self.strategy.load_checkpoint(latest_ckpt)
            start_gen = saved_gen + 1
            if history_path.exists():
                self.history = [
                    json.loads(line)
                    for line in history_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            print(f"Resumed checkpoint at generation {saved_gen}; continuing from {start_gen}.")

        for gen in range(start_gen, self.config.evolution.generations + 1):
            batch = self.dataset.sample_train_batch(
                generation=gen,
                batch_size=self.config.evolution.train_batch_size,
                seed=self.config.evolution.seed,
                overlap=self.config.evolution.batch_overlap,
            )
            stats = self.strategy.step(batch, self._eval_batch, generation=gen)
            entry: dict[str, Any] = asdict(stats)

            if gen == 1 or gen % self.config.evolution.eval_every == 0 or gen == self.config.evolution.generations:
                val_report = self.bench_runner.evaluate(
                    self.generator,
                    self.dataset.evo_val,
                    label=f"val_gen_{gen}",
                    show_progress=False,
                )
                val_overall = val_report["overall"]
                val_comp = float(val_overall["composite_score"])
                is_best = self.strategy.record_validation(val_comp)
                entry["val_composite"] = val_comp
                entry["val_ast_f1"] = float(val_overall["ast_f1"])
                entry["val_syntax_valid"] = float(val_overall["syntax_valid_rate"])
                entry["val_sandbox_acc"] = val_overall.get("sandbox_exec_acc")
                entry["is_best"] = is_best
                if is_best:
                    self.strategy.save_checkpoint(best_ckpt, generation=gen)

            self.history.append(entry)
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            self.strategy.save_checkpoint(latest_ckpt, generation=gen)

            val_str = (
                f" | val_comp={entry['val_composite']:.4f} val_ast={entry['val_ast_f1']:.4f}"
                if "val_composite" in entry
                else ""
            )
            skip_str = " [skip]" if stats.skipped_update else ""
            print(
                f"[Gen {gen:03d}/{self.config.evolution.generations:03d}] "
                f"center={stats.center_fitness:.4f} mean_fit={stats.mean_fitness:.4f} "
                f"ast={stats.mean_ast_f1:.4f} syn={stats.mean_syntax_valid:.2%} "
                f"sigma={stats.sigma:.5f}{skip_str}"
                f"{val_str} ({stats.elapsed_sec:.1f}s)"
            )

        return self.history

    def evaluate_evolved(self, baseline_report: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Restore best evolved checkpoint, evaluate on NL2SH-ALFA test split, and compare."""
        restored = self.strategy.restore_best()
        if not restored:
            best_ckpt = self.out_dir / "best_checkpoint.pt"
            if best_ckpt.exists():
                self.strategy.load_checkpoint(best_ckpt)
                self.strategy.restore_best()

        evolved_report = self.bench_runner.evaluate(
            self.generator,
            self.dataset.test,
            label="evolved",
        )
        self.bench_runner.save_report(
            evolved_report,
            self.out_dir / "evolved_report.json",
            self.out_dir / "predictions_evolved.json",
        )

        comparison = None
        if baseline_report is not None:
            comparison = compare_reports(
                baseline_report,
                evolved_report,
                bootstrap_samples=self.config.benchmark.bootstrap_samples,
                seed=self.config.benchmark.seed,
            )
            (self.out_dir / "comparison_report.json").write_text(
                json.dumps(comparison, indent=2), encoding="utf-8"
            )
        self.plot_progress(baseline_report=baseline_report, evolved_report=evolved_report)
        return evolved_report, comparison

    def plot_progress(
        self,
        baseline_report: dict[str, Any] | None = None,
        evolved_report: dict[str, Any] | None = None,
    ) -> tuple[Path | None, Path | None]:
        """Generate evolution training curves and baseline vs. evolved bar comparison PNGs."""
        curves_path: Path | None = None
        if self.history:
            gens = [h["generation"] for h in self.history]
            mean_fit = [h["mean_fitness"] for h in self.history]
            center_fit = [h.get("center_fitness", h["mean_fitness"]) for h in self.history]
            ma_fit = [
                sum(mean_fit[max(0, i - 4) : i + 1]) / len(mean_fit[max(0, i - 4) : i + 1])
                for i in range(len(mean_fit))
            ]

            fig, ax1 = plt.subplots(figsize=(8, 4.5))
            ax1.plot(gens, mean_fit, label="Train Mean Fitness", color="#93c5fd", alpha=0.8)
            ax1.plot(gens, ma_fit, label="Train Mean (5-Gen MA)", color="#2563eb", linewidth=2)
            if any(h.get("center_fitness") is not None for h in self.history):
                ax1.plot(gens, center_fit, label="Center Fitness", color="#0f172a", linestyle=":")
            ax1.set_xlabel("Generation")
            ax1.set_ylabel("Fitness")
            ax1.grid(alpha=0.25)

            val_pts = [(h["generation"], h["val_ast_f1"]) for h in self.history if "val_ast_f1" in h]
            if val_pts:
                ax2 = ax1.twinx()
                ax2.plot(
                    [p[0] for p in val_pts],
                    [p[1] for p in val_pts],
                    label="Val AST F1",
                    color="#16a34a",
                    marker="o",
                    linewidth=2,
                )
                ax2.set_ylabel("Validation AST F1")
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
            else:
                ax1.legend(loc="lower right")

            plt.title(f"Neuroevolution Progress ({self.config.model.model_id} / {self.config.evolution.strategy})")
            plt.tight_layout()
            curves_path = self.out_dir / "evolution_curves.png"
            plt.savefig(curves_path, dpi=150)
            plt.close(fig)

        comp_path: Path | None = None
        if baseline_report is not None and evolved_report is not None:
            metrics = ["ast_f1", "syntax_valid_rate", "exact_match_rate", "composite_score"]
            labels = ["AST F1", "Syntax Valid", "Exact Match", "Composite"]
            if (
                baseline_report["overall"].get("sandbox_exec_acc") is not None
                and evolved_report["overall"].get("sandbox_exec_acc") is not None
            ):
                metrics.append("sandbox_exec_acc")
                labels.append("Sandbox Exec Acc")

            base_vals = [float(baseline_report["overall"][m]) for m in metrics]
            evo_vals = [float(evolved_report["overall"][m]) for m in metrics]

            x = list(range(len(metrics)))
            width = 0.35
            fig, ax = plt.subplots(figsize=(8.5, 4.5))
            ax.bar([i - width / 2 for i in x], base_vals, width, label="Baseline", color="#64748b")
            ax.bar([i + width / 2 for i in x], evo_vals, width, label="Evolved", color="#16a34a")
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Score")
            ax.set_title("NL2SH-ALFA Benchmark: Baseline vs. Neuroevolved Qwen 3.5")
            ax.legend()
            ax.grid(axis="y", alpha=0.25)
            plt.tight_layout()
            comp_path = self.out_dir / "benchmark_comparison.png"
            plt.savefig(comp_path, dpi=150)
            plt.close(fig)

        return curves_path, comp_path
