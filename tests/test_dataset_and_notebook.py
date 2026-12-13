"""Tests for NL2SH-ALFA leakage filtering, BenchmarkRunner comparisons, and Colab notebook."""

from __future__ import annotations

import sys
from pathlib import Path

from neuro_bash.benchmark import BenchmarkRunner, compare_reports
from neuro_bash.config import BenchmarkConfig, ModelConfig
from neuro_bash.dataset import build_bundle_from_rows
from neuro_bash.model import GenerationOutput

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_notebook import write_notebook
from sync_colab import validate_notebook_cells


def test_nl2sh_leakage_filtering_and_splits() -> None:
    test_rows = [
        {"nl": "List all files in current directory", "bash": "ls -a", "bash2": "ls -la", "difficulty": 0},
        {"nl": "Count lines in file.txt", "bash": "wc -l file.txt", "bash2": "", "difficulty": 1},
        {"nl": "Find empty files here", "bash": "find . -empty", "bash2": "", "difficulty": 2},
    ]
    train_rows = [
        {"nl": "list all files in current directory!", "bash": "ls"},  # leak!
        {"nl": "Show disk usage", "bash": "df -h"},
        {"nl": "show disk usage", "bash": "df -h"},  # duplicate!
        {"nl": "Print current user", "bash": "whoami"},
        {"nl": "Show working directory", "bash": "pwd"},
        {"nl": "List processes", "bash": "ps aux"},
        {"nl": "Show kernel version", "bash": "uname -r"},
        {"nl": "Print date", "bash": "date"},
    ]

    bundle = build_bundle_from_rows(
        train_rows=train_rows,
        test_rows=test_rows,
        val_size=2,
        seed=42,
    )
    assert bundle.num_filtered_leaks == 1
    assert bundle.num_deduped_train == 1
    assert len(bundle.test) == 3
    assert len(bundle.evo_val) >= 1
    assert len(bundle.evo_train) + len(bundle.evo_val) == 6
    batch = bundle.sample_train_batch(generation=1, batch_size=3, seed=42)
    assert len(batch) == 3


class _StubGenerator:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping
        self.config = ModelConfig()

    def generate_batch(self, nl_instructions: list[str]) -> list[GenerationOutput]:
        return [
            GenerationOutput(raw_text=self.mapping[nl], command=self.mapping[nl])
            for nl in nl_instructions
        ]


def test_benchmark_runner_and_comparison(tmp_path: Path) -> None:
    test_rows = [
        {"nl": "Count lines in file.txt", "bash": "wc -l file.txt", "bash2": "", "difficulty": 0},
        {"nl": "Count error lines in app.log", "bash": "grep -c 'ERROR' app.log", "bash2": "", "difficulty": 1},
    ]
    bundle = build_bundle_from_rows(train_rows=[{"nl": "pwd", "bash": "pwd"}], test_rows=test_rows)
    runner = BenchmarkRunner(BenchmarkConfig(enable_sandbox=True, bootstrap_samples=100))

    base_gen = _StubGenerator(
        {
            "Count lines in file.txt": "ls",
            "Count error lines in app.log": "cat app.log",
        }
    )
    evo_gen = _StubGenerator(
        {
            "Count lines in file.txt": "wc -l file.txt",
            "Count error lines in app.log": "grep -c 'ERROR' app.log",
        }
    )

    base_rep = runner.evaluate(base_gen, bundle.test, label="baseline", show_progress=False)  # type: ignore[arg-type]
    evo_rep = runner.evaluate(evo_gen, bundle.test, label="evolved", show_progress=False)  # type: ignore[arg-type]

    comp = compare_reports(base_rep, evo_rep, bootstrap_samples=100)
    assert comp["deltas"]["ast_f1"] > 0.5
    assert comp["deltas"]["exact_match_rate"] == 1.0
    assert comp["deltas"]["sandbox_exec_acc"] == 1.0
    assert len(comp["top_improved"]) == 2

    runner.save_report(evo_rep, tmp_path / "rep.json", tmp_path / "preds.json")
    assert (tmp_path / "rep.json").exists()
    assert (tmp_path / "preds.json").exists()


def test_colab_notebook_build_and_validate(tmp_path: Path) -> None:
    nb_path = write_notebook(output_path=tmp_path / "test_colab.ipynb")
    code_cells = validate_notebook_cells(nb_path)
    assert code_cells == 8
