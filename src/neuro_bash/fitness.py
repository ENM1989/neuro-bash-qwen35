"""Shaped multi-component fitness function for neuroevolutionary Bash optimization."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from neuro_bash.metrics import (
    best_ref_ast_similarity,
    canonical_exact_match,
    check_bash_syntax,
    format_hygiene_score,
)
from neuro_bash.sandbox import evaluate_sandbox_equivalence


@dataclass(frozen=True)
class FitnessBreakdown:
    """Scalar fitness and component-level metrics for a single prediction."""

    fitness: float
    ast_f1: float
    syntax_valid: bool
    format_hygiene: float
    exact_match: bool
    sandbox_executed: bool
    sandbox_passed: bool
    sandbox_score: float
    pred_unsafe: bool


def evaluate_command_fitness(
    raw_output: str,
    extracted_cmd: str,
    refs: Sequence[str],
    enable_sandbox: bool = True,
    sandbox_timeout: float = 3.0,
) -> FitnessBreakdown:
    """Compute shaped scalar fitness in [-0.5, 1.0] for an individual Bash generation."""
    ast_f1 = best_ref_ast_similarity(extracted_cmd, refs)
    syntax_valid = check_bash_syntax(extracted_cmd)
    hygiene = format_hygiene_score(raw_output, extracted_cmd)
    exact = canonical_exact_match(extracted_cmd, refs)

    syntax_val = 1.0 if syntax_valid else 0.0

    sandbox_executed = False
    sandbox_passed = False
    sandbox_score = 0.0
    pred_unsafe = False

    if enable_sandbox and extracted_cmd.strip():
        sb = evaluate_sandbox_equivalence(extracted_cmd, refs, timeout=sandbox_timeout)
        sandbox_executed = sb.executed
        sandbox_passed = sb.passed
        sandbox_score = sb.score
        pred_unsafe = sb.pred_unsafe

    if pred_unsafe:
        fitness = -0.5
    elif sandbox_executed:
        gate = 0.25 + 0.75 * max(ast_f1, sandbox_score)
        fitness = 0.45 * ast_f1 + 0.30 * sandbox_score + (0.15 * syntax_val + 0.10 * hygiene) * gate
    else:
        gate = 0.25 + 0.75 * ast_f1
        fitness = 0.75 * ast_f1 + (0.15 * syntax_val + 0.10 * hygiene) * gate

    # Small bonus for exact canonical match without exceeding 1.0
    if exact and not pred_unsafe:
        fitness = min(1.0, fitness + 0.05)

    fitness = float(max(-0.5, min(1.0, fitness)))
    return FitnessBreakdown(
        fitness=fitness,
        ast_f1=ast_f1,
        syntax_valid=syntax_valid,
        format_hygiene=hygiene,
        exact_match=exact,
        sandbox_executed=sandbox_executed,
        sandbox_passed=sandbox_passed,
        sandbox_score=sandbox_score,
        pred_unsafe=pred_unsafe,
    )
