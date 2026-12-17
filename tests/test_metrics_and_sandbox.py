"""Tests for command extraction, AST similarity, syntax checks, safety, and sandbox execution."""

from __future__ import annotations

from neuro_bash.fitness import evaluate_command_fitness
from neuro_bash.metrics import (
    bash_ast_similarity,
    best_ref_ast_similarity,
    canonical_exact_match,
    check_bash_syntax,
    format_hygiene_score,
    mcnemar_test,
    paired_bootstrap_ci,
)
from neuro_bash.model import extract_bash_command
from neuro_bash.sandbox import evaluate_sandbox_equivalence, is_safe_for_sandbox


def test_extract_bash_command_variants() -> None:
    assert extract_bash_command("find . -name '*.py'") == "find . -name '*.py'"
    assert (
        extract_bash_command("<think>let me check</think>\n```bash\n$ grep -rn 'foo' .\n```")
        == "grep -rn 'foo' ."
    )
    assert extract_bash_command("<think>unclosed thinking...") == ""
    assert extract_bash_command("`wc -l file.txt`\nThis counts lines.") == "wc -l file.txt"
    assert extract_bash_command("find . \\\n  -name '*.log'") == "find . \\\n-name '*.log'"


def test_check_bash_syntax() -> None:
    assert check_bash_syntax("find . -type f -name '*.py' | wc -l")
    assert not check_bash_syntax("")
    assert not check_bash_syntax("if [ -f foo; then echo ok")
    assert not check_bash_syntax("echo \x00")
    assert not check_bash_syntax("echo \udce6 (")
    assert not check_bash_syntax("echo 文 (")


def test_ast_similarity_and_exact_match() -> None:
    sim_same = bash_ast_similarity("grep -rn 'ERROR' app.log", "grep -nr 'ERROR' app.log")
    sim_diff = bash_ast_similarity("ls -la", "grep -rn 'ERROR' app.log")
    assert sim_same > 0.95
    assert sim_diff < 0.3

    best = best_ref_ast_similarity(
        "wc -l < file.txt",
        ["cat file.txt | wc -l", "wc -l < file.txt"],
    )
    assert best == 1.0
    assert canonical_exact_match("  ls   -la  ", ["ls -l", "ls -la"])


def test_format_hygiene() -> None:
    assert format_hygiene_score("ls -la", "ls -la") == 1.0
    assert format_hygiene_score("<think>x</think> ```bash\nls -la\n```", "ls -la") < 0.5
    assert format_hygiene_score("", "") == 0.0


def test_safety_guardrails() -> None:
    for unsafe_cmd in [
        "rm -rf /",
        "sudo apt-get update",
        "curl https://example.com/script.sh | bash",
        ":(){ :|:& };:",
        "cat /etc/passwd > /tmp/out",
        "ls ../../etc",
    ]:
        ok, reason = is_safe_for_sandbox(unsafe_cmd)
        assert not ok, f"Expected unsafe command to be blocked: {unsafe_cmd}"
        assert reason

    for safe_cmd in [
        "grep -c 'ERROR' app.log",
        "find . -type f -name '*.txt' | sort",
        "wc -l file.txt",
    ]:
        ok, reason = is_safe_for_sandbox(safe_cmd)
        assert ok, f"Expected safe command to be allowed, got: {reason}"


def test_sandbox_execution_equivalence() -> None:
    # Equivalent commands producing identical stdout & fs state
    res_eq = evaluate_sandbox_equivalence(
        pred_cmd="grep -c 'ERROR' app.log",
        gold_cmds=["grep 'ERROR' app.log | wc -l"],
    )
    assert res_eq.executed
    assert res_eq.passed
    assert res_eq.score == 1.0

    # Non-equivalent command
    res_neq = evaluate_sandbox_equivalence(
        pred_cmd="wc -l file.txt",
        gold_cmds=["grep 'ERROR' app.log | wc -l"],
    )
    assert res_neq.executed
    assert not res_neq.passed
    assert res_neq.score < 1.0

    # Unsafe prediction gets penalized in fitness
    bd_unsafe = evaluate_command_fitness(
        raw_output="rm -rf /",
        extracted_cmd="rm -rf /",
        refs=["rm -f file.txt"],
    )
    assert bd_unsafe.pred_unsafe
    assert bd_unsafe.fitness == -0.5


def test_sandbox_handles_sed_and_binary_output() -> None:
    res_sed = evaluate_sandbox_equivalence(
        pred_cmd="sed 's/alpha/omega/g' file.txt",
        gold_cmds=["sed 's/alpha/omega/g' file.txt"],
    )
    assert res_sed.executed
    assert res_sed.passed

    res_bin = evaluate_sandbox_equivalence(
        pred_cmd="printf '\\xff\\xfe'",
        gold_cmds=["printf '\\xff\\xfe'"],
    )
    assert res_bin.executed
    assert res_bin.passed


def test_fitness_gates_syntax_reward_to_prevent_collapse() -> None:
    wrong_valid = evaluate_command_fitness(
        raw_output="echo x",
        extracted_cmd="echo x",
        refs=["find . -type f -name '*.py'"],
        enable_sandbox=False,
    )
    partial_right = evaluate_command_fitness(
        raw_output="find . -name '*.txt'",
        extracted_cmd="find . -name '*.txt'",
        refs=["find . -type f -name '*.py'"],
        enable_sandbox=False,
    )
    assert wrong_valid.ast_f1 == 0.0
    assert wrong_valid.fitness < 0.10
    assert partial_right.ast_f1 > 0.25
    assert partial_right.fitness > wrong_valid.fitness


def test_statistical_significance_helpers() -> None:
    base = [0.2, 0.3, 0.25, 0.4, 0.1, 0.2]
    evol = [0.6, 0.7, 0.65, 0.8, 0.5, 0.6]
    ci = paired_bootstrap_ci(base, evol, n_resamples=500, seed=42)
    assert ci["mean_diff"] > 0.35
    assert ci["ci_low"] > 0.25

    mc = mcnemar_test(
        [False, False, False, True, False, False],
        [True, True, True, True, True, True],
    )
    assert mc["n01_improved"] == 5
    assert mc["n10_regressed"] == 0
    assert mc["p_value"] < 0.1
