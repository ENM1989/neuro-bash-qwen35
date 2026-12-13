"""NL2SH-ALFA benchmark runner, stratified reporting, and statistical comparison."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm

from neuro_bash.config import BenchmarkConfig
from neuro_bash.dataset import BashTask
from neuro_bash.fitness import evaluate_command_fitness
from neuro_bash.metrics import mcnemar_test, paired_bootstrap_ci
from neuro_bash.model import QwenBashGenerator

DIFFICULTY_LABELS = {0: "Easy", 1: "Medium", 2: "Hard"}


@dataclass
class TaskEvalRecord:
    task_id: int
    nl: str
    pred: str
    raw_output: str
    bash: str
    bash2: str
    difficulty: int | None
    fitness: float
    ast_f1: float
    syntax_valid: bool
    format_hygiene: float
    exact_match: bool
    sandbox_executed: bool
    sandbox_passed: bool
    sandbox_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.task_id,
            "nl": self.nl,
            "pred": self.pred,
            "raw_output": self.raw_output,
            "bash": self.bash,
            "bash2": self.bash2,
            "difficulty": self.difficulty,
            "fitness": self.fitness,
            "ast_f1": self.ast_f1,
            "syntax_valid": self.syntax_valid,
            "format_hygiene": self.format_hygiene,
            "exact_match": self.exact_match,
            "sandbox_executed": self.sandbox_executed,
            "sandbox_passed": self.sandbox_passed,
            "sandbox_score": self.sandbox_score,
        }


def _aggregate_records(records: Sequence[TaskEvalRecord]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "composite_score": 0.0,
            "ast_f1": 0.0,
            "syntax_valid_rate": 0.0,
            "exact_match_rate": 0.0,
            "format_hygiene": 0.0,
            "sandbox_exec_acc": None,
            "sandbox_coverage": 0.0,
        }

    sb_records = [r for r in records if r.sandbox_executed]
    sb_acc = (
        sum(1 for r in sb_records if r.sandbox_passed) / len(sb_records)
        if sb_records
        else None
    )
    return {
        "count": n,
        "composite_score": sum(r.fitness for r in records) / n,
        "ast_f1": sum(r.ast_f1 for r in records) / n,
        "syntax_valid_rate": sum(1 for r in records if r.syntax_valid) / n,
        "exact_match_rate": sum(1 for r in records if r.exact_match) / n,
        "format_hygiene": sum(r.format_hygiene for r in records) / n,
        "sandbox_exec_acc": sb_acc,
        "sandbox_coverage": len(sb_records) / n,
    }


def build_report(label: str, records: Sequence[TaskEvalRecord]) -> dict[str, Any]:
    """Aggregate overall and per-difficulty benchmark statistics."""
    by_diff: dict[str, dict[str, Any]] = {}
    for diff_key, diff_name in DIFFICULTY_LABELS.items():
        subset = [r for r in records if r.difficulty == diff_key]
        if subset:
            by_diff[diff_name] = _aggregate_records(subset)

    return {
        "label": label,
        "overall": _aggregate_records(records),
        "by_difficulty": by_diff,
        "records": [r.to_dict() for r in records],
    }


def compare_reports(
    baseline_report: dict[str, Any],
    evolved_report: dict[str, Any],
    bootstrap_samples: int = 1000,
    seed: int = 42,
    top_k_examples: int = 8,
) -> dict[str, Any]:
    """Compute deltas, statistical significance, and top qualitative command changes."""
    b_overall = baseline_report["overall"]
    e_overall = evolved_report["overall"]

    deltas: dict[str, float | None] = {}
    for key in (
        "composite_score",
        "ast_f1",
        "syntax_valid_rate",
        "exact_match_rate",
        "format_hygiene",
        "sandbox_exec_acc",
    ):
        bv = b_overall.get(key)
        ev = e_overall.get(key)
        deltas[key] = (ev - bv) if (bv is not None and ev is not None) else None

    b_recs = baseline_report.get("records", [])
    e_recs = evolved_report.get("records", [])

    b_ast = [float(r["ast_f1"]) for r in b_recs]
    e_ast = [float(r["ast_f1"]) for r in e_recs]
    b_comp = [float(r["fitness"]) for r in b_recs]
    e_comp = [float(r["fitness"]) for r in e_recs]

    ast_ci = paired_bootstrap_ci(b_ast, e_ast, n_resamples=bootstrap_samples, seed=seed)
    comp_ci = paired_bootstrap_ci(b_comp, e_comp, n_resamples=bootstrap_samples, seed=seed)

    # McNemar on tasks where both ran in sandbox (or fallback to exact_match/syntax)
    paired_sb = [
        (bool(br["sandbox_passed"]), bool(er["sandbox_passed"]))
        for br, er in zip(b_recs, e_recs)
        if br.get("sandbox_executed") and er.get("sandbox_executed")
    ]
    if paired_sb:
        sb_mcnemar = mcnemar_test([p[0] for p in paired_sb], [p[1] for p in paired_sb])
    else:
        sb_mcnemar = None

    exact_mcnemar = (
        mcnemar_test(
            [bool(r["exact_match"]) for r in b_recs],
            [bool(r["exact_match"]) for r in e_recs],
        )
        if b_recs and len(b_recs) == len(e_recs)
        else None
    )

    by_diff_deltas: dict[str, dict[str, float | None]] = {}
    for diff_name in DIFFICULTY_LABELS.values():
        bd = baseline_report.get("by_difficulty", {}).get(diff_name)
        ed = evolved_report.get("by_difficulty", {}).get(diff_name)
        if bd and ed:
            by_diff_deltas[diff_name] = {
                "baseline_ast_f1": bd["ast_f1"],
                "evolved_ast_f1": ed["ast_f1"],
                "delta_ast_f1": ed["ast_f1"] - bd["ast_f1"],
                "baseline_composite": bd["composite_score"],
                "evolved_composite": ed["composite_score"],
                "delta_composite": ed["composite_score"] - bd["composite_score"],
            }

    diffs = []
    for br, er in zip(b_recs, e_recs):
        gain = float(er["fitness"]) - float(br["fitness"])
        diffs.append(
            {
                "nl": br["nl"],
                "ref": br["bash"],
                "baseline_pred": br["pred"],
                "evolved_pred": er["pred"],
                "baseline_fitness": br["fitness"],
                "evolved_fitness": er["fitness"],
                "gain": gain,
            }
        )
    diffs.sort(key=lambda x: x["gain"], reverse=True)

    return {
        "baseline_overall": b_overall,
        "evolved_overall": e_overall,
        "deltas": deltas,
        "by_difficulty": by_diff_deltas,
        "ast_f1_bootstrap_ci": ast_ci,
        "composite_bootstrap_ci": comp_ci,
        "sandbox_mcnemar": sb_mcnemar,
        "exact_match_mcnemar": exact_mcnemar,
        "top_improved": [d for d in diffs if d["gain"] > 0][:top_k_examples],
        "top_regressed": [d for d in reversed(diffs) if d["gain"] < 0][:top_k_examples],
    }


class BenchmarkRunner:
    """Runs full or subset NL2SH-ALFA evaluations and exports reports/predictions."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config

    def evaluate(
        self,
        generator: QwenBashGenerator,
        tasks: Sequence[BashTask],
        label: str = "eval",
        show_progress: bool = True,
    ) -> dict[str, Any]:
        prompts = [t.nl for t in tasks]
        generations = generator.generate_batch(prompts)

        records: list[TaskEvalRecord] = []
        iterator = zip(tasks, generations)
        if show_progress:
            iterator = tqdm(iterator, total=len(tasks), desc=f"Benchmark ({label})", leave=False)

        for task, gen in iterator:
            bd = evaluate_command_fitness(
                raw_output=gen.raw_text,
                extracted_cmd=gen.command,
                refs=task.refs,
                enable_sandbox=self.config.enable_sandbox,
                sandbox_timeout=self.config.sandbox_timeout_sec,
            )
            records.append(
                TaskEvalRecord(
                    task_id=task.task_id,
                    nl=task.nl,
                    pred=gen.command,
                    raw_output=gen.raw_text,
                    bash=task.primary_ref,
                    bash2=task.alt_ref,
                    difficulty=task.difficulty,
                    fitness=bd.fitness,
                    ast_f1=bd.ast_f1,
                    syntax_valid=bd.syntax_valid,
                    format_hygiene=bd.format_hygiene,
                    exact_match=bd.exact_match,
                    sandbox_executed=bd.sandbox_executed,
                    sandbox_passed=bd.sandbox_passed,
                    sandbox_score=bd.sandbox_score,
                )
            )
        return build_report(label=label, records=records)

    @staticmethod
    def save_report(report: dict[str, Any], report_path: str | Path, predictions_path: str | Path | None = None) -> None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        summary_only = {k: v for k, v in report.items() if k != "records"}
        rp.write_text(json.dumps(summary_only, indent=2), encoding="utf-8")

        if predictions_path is not None:
            pp = Path(predictions_path)
            pp.parent.mkdir(parents=True, exist_ok=True)
            pp.write_text(json.dumps(report.get("records", []), indent=2), encoding="utf-8")
