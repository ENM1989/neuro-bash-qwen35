"""Bash syntax validation, AST similarity scoring, hygiene, and statistical tests."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest

_BASH_OPERATORS = {"|", "||", "&&", ";", ">", ">>", "<", "<<", "2>", "2>&1", "&", "$(", ")"}


def check_bash_syntax(cmd: str, timeout: float = 2.0) -> bool:
    """Verify GNU Bash syntax validity using `bash -n`."""
    cleaned = cmd.strip()
    if not cleaned or "\x00" in cleaned:
        return False
    try:
        proc = subprocess.run(
            ["bash", "-n", "-c", cleaned],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except (subprocess.TimeoutExpired, OSError, ValueError, UnicodeError):
        return False


def _walk_bashlex_node(node: object, features: Counter[str], expect_cmd: bool = False) -> None:
    """Recursively extract structural command/flag/operator/arg features from a bashlex AST."""
    kind = getattr(node, "kind", None)

    if kind == "command":
        parts = getattr(node, "parts", []) or []
        first_word_seen = False
        for part in parts:
            pkind = getattr(part, "kind", None)
            if pkind == "word" and not first_word_seen:
                word = getattr(part, "word", "")
                if word:
                    features[f"cmd:{word}"] += 1
                    first_word_seen = True
                for sub in getattr(part, "parts", []) or []:
                    _walk_bashlex_node(sub, features, expect_cmd=False)
            else:
                _walk_bashlex_node(part, features, expect_cmd=False)
        return

    if kind == "word":
        word = getattr(node, "word", "")
        if word:
            if word.startswith("-") and len(word) > 1:
                # Split combined short flags like `-la` into individual flags + whole flag
                if not word.startswith("--") and word[1:].isalpha() and len(word) <= 5:
                    for ch in word[1:]:
                        features[f"flag:-{ch}"] += 1
                else:
                    features[f"flag:{word}"] += 1
            else:
                features[f"arg:{word}"] += 1
        for sub in getattr(node, "parts", []) or []:
            _walk_bashlex_node(sub, features, expect_cmd=False)
        return

    if kind == "pipe":
        features["op:|"] += 1
    elif kind == "operator":
        op = getattr(node, "op", "")
        if op:
            features[f"op:{op}"] += 1
    elif kind == "redirect":
        rtype = getattr(node, "type", ">")
        features[f"op:{rtype}"] += 1
        output = getattr(node, "output", None)
        if output is not None and not isinstance(output, int):
            _walk_bashlex_node(output, features, expect_cmd=False)
        return
    elif kind == "commandsubstitution":
        features["op:$()"] += 1
    elif kind == "pipeline":
        pass

    for child_attr in ("parts", "list", "command"):
        children = getattr(node, child_attr, None)
        if isinstance(children, list):
            for child in children:
                _walk_bashlex_node(child, features, expect_cmd=expect_cmd)
        elif children is not None:
            _walk_bashlex_node(children, features, expect_cmd=expect_cmd)


def _fallback_tokenize_features(cmd: str) -> Counter[str]:
    """Fallback shlex + operator tokenizer when bashlex cannot parse exotic shell syntax."""
    features: Counter[str] = Counter()
    spaced = re.sub(r"(\|\||&&|>>|<<|2>&1|2>|[|;<>()])", r" \1 ", cmd)
    try:
        tokens = shlex.split(spaced, posix=True)
    except ValueError:
        tokens = spaced.split()

    expect_cmd = True
    for tok in tokens:
        if tok in _BASH_OPERATORS or tok in {"(", ")"}:
            features[f"op:{tok}"] += 1
            if tok in {"|", "||", "&&", ";", "$("}:
                expect_cmd = True
            continue
        if expect_cmd:
            features[f"cmd:{tok}"] += 1
            expect_cmd = False
        elif tok.startswith("-") and len(tok) > 1:
            if not tok.startswith("--") and tok[1:].isalpha() and len(tok) <= 5:
                for ch in tok[1:]:
                    features[f"flag:-{ch}"] += 1
            else:
                features[f"flag:{tok}"] += 1
        else:
            features[f"arg:{tok}"] += 1
    return features


def parse_bash_features(cmd: str) -> Counter[str]:
    """Extract structural Bash AST multiset features with bashlex and shlex fallback."""
    cleaned = cmd.strip()
    if not cleaned:
        return Counter()
    try:
        import bashlex
        from bashlex import errors as bashlex_errors

        try:
            trees = bashlex.parse(cleaned)
        except (
            bashlex_errors.ParsingError,
            NotImplementedError,
            ValueError,
            IndexError,
            TypeError,
            AttributeError,
        ):
            trees = []
        features: Counter[str] = Counter()
        for tree in trees:
            _walk_bashlex_node(tree, features)
        if features:
            return features
    except ImportError:
        pass
    return _fallback_tokenize_features(cleaned)


def _feature_weight(key: str) -> float:
    if key.startswith("cmd:"):
        return 2.0
    if key.startswith(("flag:", "op:")):
        return 1.5
    return 1.0


def bash_ast_similarity(pred: str, ref: str) -> float:
    """Compute weighted multiset F1 over Bash AST features (NLC2CMD-aligned)."""
    f_pred = parse_bash_features(pred)
    f_ref = parse_bash_features(ref)
    if not f_pred or not f_ref:
        return 0.0

    pred_total = sum(count * _feature_weight(k) for k, count in f_pred.items())
    ref_total = sum(count * _feature_weight(k) for k, count in f_ref.items())
    if pred_total == 0.0 or ref_total == 0.0:
        return 0.0

    overlap = 0.0
    for key, p_count in f_pred.items():
        if key in f_ref:
            overlap += min(p_count, f_ref[key]) * _feature_weight(key)

    if overlap == 0.0:
        return 0.0
    precision = overlap / pred_total
    recall = overlap / ref_total
    return float(2.0 * precision * recall / (precision + recall))


def best_ref_ast_similarity(pred: str, refs: Sequence[str]) -> float:
    """Maximum AST similarity across all valid reference commands (`bash`, `bash2`)."""
    scores = [bash_ast_similarity(pred, r) for r in refs if r and r.strip()]
    return max(scores) if scores else 0.0


def canonicalize_bash(cmd: str) -> str:
    """Normalize whitespace and optional leading/trailing spacing for canonical match."""
    cleaned = cmd.strip()
    if not cleaned:
        return ""
    try:
        tokens = shlex.split(cleaned, posix=True)
        return " ".join(tokens)
    except ValueError:
        return re.sub(r"\s+", " ", cleaned)


def canonical_exact_match(pred: str, refs: Sequence[str]) -> bool:
    """Return True if normalized predicted command matches any reference command."""
    norm_pred = canonicalize_bash(pred)
    if not norm_pred:
        return False
    return any(norm_pred == canonicalize_bash(r) for r in refs if r and r.strip())


def format_hygiene_score(raw_output: str, extracted_cmd: str) -> float:
    """Score cleanliness of model generation (penalizes chatter, fences, <think>, empty)."""
    if not extracted_cmd.strip():
        return 0.0
    raw = raw_output.strip()
    score = 1.0
    if "<think>" in raw.lower():
        score -= 0.35
    if "```" in raw:
        score -= 0.25
    if raw != extracted_cmd.strip():
        # Extra lines or prompt wrappers existed
        extra_chars = max(0, len(raw) - len(extracted_cmd.strip()))
        score -= min(0.30, extra_chars / 120.0)
    return float(max(0.0, min(1.0, score)))


def paired_bootstrap_ci(
    base_scores: Sequence[float],
    evolved_scores: Sequence[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap mean difference and 95% confidence interval."""
    if len(base_scores) != len(evolved_scores) or len(base_scores) == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}

    diffs = np.asarray(evolved_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
    }


def mcnemar_test(base_pass: Sequence[bool], evolved_pass: Sequence[bool]) -> dict[str, float | int]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    if len(base_pass) != len(evolved_pass):
        raise ValueError("base_pass and evolved_pass must have the same length")
    n01 = sum(1 for b, e in zip(base_pass, evolved_pass) if (not b) and e)
    n10 = sum(1 for b, e in zip(base_pass, evolved_pass) if b and (not e))
    discordant = n01 + n10
    if discordant == 0:
        return {"n01_improved": n01, "n10_regressed": n10, "p_value": 1.0}
    res = binomtest(n01, n=discordant, p=0.5, alternative="two-sided")
    return {"n01_improved": n01, "n10_regressed": n10, "p_value": float(res.pvalue)}
