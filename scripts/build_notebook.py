"""Programmatic generator for the Google Colab notebook (`notebooks/neuro_bash_colab.ipynb`)."""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat
from nbformat import NotebookNode
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

DEFAULT_REPO_OWNER = "ENM1989"
DEFAULT_REPO_NAME = "neuro-bash-qwen35"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "notebooks" / "neuro_bash_colab.ipynb"


def build_notebook(
    repo_owner: str = DEFAULT_REPO_OWNER,
    repo_name: str = DEFAULT_REPO_NAME,
) -> NotebookNode:
    """Construct the complete Colab notebook with GPU metadata and #@param UI cells."""
    repo_slug = f"{repo_owner}/{repo_name}"

    cells: list[NotebookNode] = []

    # 1. Title & Overview
    cells.append(
        new_markdown_cell(
            "# Neuro-Bash: Neuroevolutionary Fine-Tuning of Qwen 3.5 for Linux Commands\n\n"
            "Fine-tunes **`Qwen/Qwen3.5-0.8B`** (or `Qwen/Qwen3.5-2B`) on generating Linux/Bash commands "
            "without backpropagation using **Antithetic LoRA Evolution Strategies (`lora_es`)** or "
            "**EGGROLL (`eggroll`)**.\n\n"
            "Progress is measured against **MIT-CSAIL's `westenfelder/NL2SH-ALFA`** benchmark "
            "(600 verified tasks across Easy / Medium / Hard) using:\n"
            "- **Bash AST Similarity F1** (`bashlex` structural command/flag/operator F1 against `bash` & `bash2`)\n"
            "- **GNU Bash Syntax Validity** (`bash -n`)\n"
            "- **Safe Isolated Sandbox Execution Equivalence** (exit code + stdout + filesystem diff)\n"
            "- **Paired Bootstrap 95% CI & McNemar Significance Test**\n\n"
            "**Colab Setup Checklist:**\n"
            "1. Select **Runtime -> Change runtime type -> L4 GPU** (recommended; also works on T4 or A100).\n"
            "2. Run all cells top-to-bottom (no GitHub tokens required)."
        )
    )

    # 2. GPU check & dependencies
    cells.append(
        new_code_cell(
            "#@title 1. Check GPU Runtime & Install Dependencies\n"
            "import torch\n\n"
            "if torch.cuda.is_available():\n"
            "    gpu_name = torch.cuda.get_device_name(0)\n"
            "    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)\n"
            "    bf16_ok = torch.cuda.is_bf16_supported()\n"
            "    print(f'GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bfloat16: {bf16_ok}')\n"
            "else:\n"
            "    print('WARNING: No GPU detected. Switch Runtime -> L4 GPU for acceptable speed.')\n\n"
            "!pip install -q \"transformers>=4.57\" \"peft>=0.14\" accelerate datasets bashlex pydantic scipy matplotlib tqdm\n"
        )
    )

    # 3. Public GitHub Repo Sync
    cells.append(
        new_code_cell(
            "#@title 2. Sync Latest Project Code from GitHub\n"
            "import importlib\n"
            "import os\n"
            "import subprocess\n"
            "import sys\n\n"
            f"REPO_SLUG = \"{repo_slug}\"\n"
            f"REPO_DIR = \"/content/{repo_name}\"\n"
            "repo_url = f'https://github.com/{REPO_SLUG}.git'\n\n"
            "if not os.path.isdir(REPO_DIR):\n"
            "    subprocess.run(['git', 'clone', repo_url, REPO_DIR], check=True)\n"
            "else:\n"
            "    subprocess.run(['git', 'pull', '--ff-only', 'origin', 'main'], cwd=REPO_DIR, check=True)\n\n"
            "os.chdir(REPO_DIR)\n"
            "subprocess.run(\n"
            "    [sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO_DIR, '--no-deps', '--no-build-isolation'],\n"
            "    check=True,\n"
            ")\n"
            "src_dir = os.path.join(REPO_DIR, 'src')\n"
            "if src_dir not in sys.path:\n"
            "    sys.path.insert(0, src_dir)\n"
            "importlib.invalidate_caches()\n"
            "for _mod_name in list(sys.modules):\n"
            "    if _mod_name == 'neuro_bash' or _mod_name.startswith('neuro_bash.'):\n"
            "        del sys.modules[_mod_name]\n"
            "import neuro_bash\n"
            "commit_sha = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO_DIR, text=True).strip()\n"
            "print(f'Repository synced ({commit_sha}) and neuro_bash {neuro_bash.__version__} loaded from {neuro_bash.__file__}')\n"
        )
    )

    # 4. Google Drive Persistence
    cells.append(
        new_code_cell(
            "#@title 3. Configure Google Drive Persistence (Checkpoints & Reports)\n"
            "import os\n\n"
            "USE_GOOGLE_DRIVE = True #@param {type:\"boolean\"}\n"
            f"DRIVE_BASE_DIR = \"/content/drive/MyDrive/{repo_name}/runs\" #@param {{type:\"string\"}}\n"
            f"LOCAL_BASE_DIR = \"/content/{repo_name}/runs\" #@param {{type:\"string\"}}\n\n"
            "if USE_GOOGLE_DRIVE:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive')\n"
            "    RUNS_ROOT = DRIVE_BASE_DIR\n"
            "else:\n"
            "    RUNS_ROOT = LOCAL_BASE_DIR\n\n"
            "os.makedirs(RUNS_ROOT, exist_ok=True)\n"
            "print(f'Artifacts & checkpoints will be saved to: {RUNS_ROOT}')\n"
        )
    )

    # 5. Experiment Configuration
    cells.append(
        new_code_cell(
            "#@title 4. Experiment Hyperparameters\n"
            "MODEL_ID = \"Qwen/Qwen3.5-0.8B\" #@param [\"Qwen/Qwen3.5-0.8B\", \"Qwen/Qwen3.5-2B\"]\n"
            "STRATEGY = \"lora_es\" #@param [\"lora_es\", \"eggroll\"]\n"
            "RUN_NAME = \"qwen35_08b_lora_es_v3\" #@param {type:\"string\"}\n"
            "GENERATIONS = 60 #@param {type:\"integer\"}\n"
            "POPULATION_SIZE = 24 #@param {type:\"integer\"}\n"
            "TRAIN_BATCH_SIZE = 24 #@param {type:\"integer\"}\n"
            "EVAL_BATCH_SIZE = 16 #@param {type:\"integer\"}\n"
            "SIGMA = 0.001 #@param {type:\"number\"}\n"
            "LR = 0.0002 #@param {type:\"number\"}\n"
            "LORA_R = 8 #@param {type:\"integer\"}\n"
            "LORA_ALPHA = 16 #@param {type:\"integer\"}\n"
            "EGGROLL_RANK = 4 #@param {type:\"integer\"}\n"
            "FITNESS_SHAPING = \"pair_zscore\" #@param [\"pair_zscore\", \"centered_rank\", \"zscore\"]\n"
            "REF_PROB_WEIGHT = 0.2 #@param {type:\"number\"}\n"
            "BATCH_OVERLAP = 0.5 #@param {type:\"number\"}\n"
            "ADAPT_SIGMA = True #@param {type:\"boolean\"}\n"
            "EVAL_EVERY = 5 #@param {type:\"integer\"}\n"
            "VAL_SIZE = 150 #@param {type:\"integer\"}\n"
            "TEST_LIMIT = 0 #@param {type:\"integer\"}\n"
            "ENABLE_SANDBOX = False #@param {type:\"boolean\"}\n"
            "RESUME_FROM_CHECKPOINT = True #@param {type:\"boolean\"}\n"
            "SEED = 42 #@param {type:\"integer\"}\n\n"
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            f"_src_path = \"/content/{repo_name}/src\"\n"
            "if os.path.isdir(_src_path) and _src_path not in sys.path:\n"
            "    sys.path.insert(0, _src_path)\n\n"
            "from neuro_bash.config import BenchmarkConfig, EvolutionConfig, ExperimentConfig, ModelConfig\n\n"
            "exp_config = ExperimentConfig(\n"
            "    model=ModelConfig(\n"
            "        model_id=MODEL_ID,\n"
            "        batch_size=EVAL_BATCH_SIZE,\n"
            "        enable_thinking=False,\n"
            "    ),\n"
            "    evolution=EvolutionConfig(\n"
            "        strategy=STRATEGY,\n"
            "        generations=GENERATIONS,\n"
            "        population_size=POPULATION_SIZE,\n"
            "        train_batch_size=TRAIN_BATCH_SIZE,\n"
            "        sigma=SIGMA,\n"
            "        lr=LR,\n"
            "        lora_r=LORA_R,\n"
            "        lora_alpha=LORA_ALPHA,\n"
            "        eggroll_rank=EGGROLL_RANK,\n"
            "        fitness_shaping=FITNESS_SHAPING,\n"
            "        ref_prob_weight=REF_PROB_WEIGHT,\n"
            "        batch_overlap=BATCH_OVERLAP,\n"
            "        adapt_sigma=ADAPT_SIGMA,\n"
            "        eval_every=EVAL_EVERY,\n"
            "        seed=SEED,\n"
            "    ),\n"
            "    benchmark=BenchmarkConfig(\n"
            "        val_size=VAL_SIZE,\n"
            "        test_limit=None if TEST_LIMIT <= 0 else TEST_LIMIT,\n"
            "        enable_sandbox=ENABLE_SANDBOX,\n"
            "        seed=SEED,\n"
            "    ),\n"
            "    output_dir=str(Path(RUNS_ROOT) / RUN_NAME),\n"
            "    run_name=RUN_NAME,\n"
            ")\n"
            "print(exp_config.model_dump_json(indent=2))\n"
        )
    )

    # 6. Load Dataset, Model, and Baseline Benchmark
    cells.append(
        new_code_cell(
            "#@title 5. Load NL2SH-ALFA, Initialize Qwen 3.5 & Run Baseline Benchmark\n"
            "import json\n"
            "from pathlib import Path\n"
            "from neuro_bash.dataset import load_nl2sh_alfa\n"
            "from neuro_bash.model import QwenBashGenerator, discover_text_linear_modules\n"
            "from neuro_bash.trainer import NeuroEvolutionTrainer\n\n"
            "dataset_bundle = load_nl2sh_alfa(exp_config.benchmark)\n"
            "print(\n"
            "    f'NL2SH-ALFA loaded -> evo_train={len(dataset_bundle.evo_train)}, '\n"
            "    f'evo_val={len(dataset_bundle.evo_val)}, test={len(dataset_bundle.test)} '\n"
            "    f'(filtered_leaks={dataset_bundle.num_filtered_leaks}, deduped={dataset_bundle.num_deduped_train})'\n"
            ")\n\n"
            "generator = QwenBashGenerator(exp_config.model)\n"
            "print('Discovered text linear targets:', discover_text_linear_modules(generator.model))\n\n"
            "trainer = NeuroEvolutionTrainer(generator=generator, dataset=dataset_bundle, config=exp_config)\n"
            "print(f'Attached {exp_config.evolution.strategy} | Evolved params: {trainer.strategy.trainable_parameter_count():,}')\n\n"
            "# Evaluate baseline before any evolutionary updates (with LoRA zeros / delta zeros this matches base model)\n"
            "baseline_report = trainer.run_baseline()\n"
            "print('\\n=== BASELINE BENCHMARK (NL2SH-ALFA) ===')\n"
            "print(json.dumps(baseline_report['overall'], indent=2))\n"
            "print('By Difficulty:', json.dumps(baseline_report['by_difficulty'], indent=2))\n"
        )
    )

    # 7. Run Neuroevolution Loop
    cells.append(
        new_code_cell(
            "#@title 6. Run Neuroevolutionary Fine-Tuning\n"
            "history = trainer.train(resume=RESUME_FROM_CHECKPOINT)\n"
            "print(f'Completed {len(history)} total logged generations.')\n"
        )
    )

    # 8. Evolved Evaluation, Significance Tests & Plots
    cells.append(
        new_code_cell(
            "#@title 7. Final Evolved Benchmark, Comparison & Plots\n"
            "import json\n"
            "from IPython.display import Image, display\n\n"
            "evolved_report, comparison = trainer.evaluate_evolved(baseline_report=baseline_report)\n"
            "print('=== EVOLVED BENCHMARK (NL2SH-ALFA) ===')\n"
            "print(json.dumps(evolved_report['overall'], indent=2))\n\n"
            "if comparison is not None:\n"
            "    print('\\n=== DELTAS (EVOLVED - BASELINE) ===')\n"
            "    print(json.dumps(comparison['deltas'], indent=2))\n"
            "    print('\\n=== STATISTICAL SIGNIFICANCE ===')\n"
            "    print('AST F1 95% Bootstrap CI:', comparison['ast_f1_bootstrap_ci'])\n"
            "    print('Composite 95% Bootstrap CI:', comparison['composite_bootstrap_ci'])\n"
            "    print('Sandbox McNemar:', comparison['sandbox_mcnemar'])\n"
            "    print('Exact Match McNemar:', comparison['exact_match_mcnemar'])\n"
            "    print('\\n=== TOP IMPROVED EXAMPLES ===')\n"
            "    for ex in comparison['top_improved'][:5]:\n"
            "        print(f\"NL: {ex['nl']}\\n  Ref: {ex['ref']}\\n  Base: {ex['baseline_pred']}\\n  Evol: {ex['evolved_pred']} (gain={ex['gain']:+.3f})\\n\")\n\n"
            "curves_img = trainer.out_dir / 'evolution_curves.png'\n"
            "comp_img = trainer.out_dir / 'benchmark_comparison.png'\n"
            "if curves_img.exists():\n"
            "    display(Image(filename=str(curves_img)))\n"
            "if comp_img.exists():\n"
            "    display(Image(filename=str(comp_img)))\n"
        )
    )

    # 9. Interactive Side-by-Side Tester
    cells.append(
        new_code_cell(
            "#@title 8. Interactive Base vs. Evolved Command Tester\n"
            "PROMPT = \"find all python files modified in the last 7 days\" #@param {type:\"string\"}\n\n"
            "from neuro_bash.evolution.eggroll import EggrollES\n"
            "from neuro_bash.evolution.lora_es import LoRAES\n\n"
            "evolved_out = generator.generate_batch([PROMPT])[0]\n"
            "if isinstance(trainer.strategy, LoRAES) and hasattr(generator.model, 'disable_adapter'):\n"
            "    with generator.model.disable_adapter():\n"
            "        base_out = generator.generate_batch([PROMPT])[0]\n"
            "elif isinstance(trainer.strategy, EggrollES):\n"
            "    # Temporarily restore base weights for comparison, then re-sync deltas\n"
            "    for name, param in trainer.strategy.param_refs.items():\n"
            "        param.data.copy_(trainer.strategy.base_weights[name].to(dtype=param.dtype))\n"
            "    base_out = generator.generate_batch([PROMPT])[0]\n"
            "    trainer.strategy._sync_delta_to_model()\n"
            "else:\n"
            "    base_out = None\n\n"
            "print(f'Task:    {PROMPT}')\n"
            "if base_out is not None:\n"
            "    print(f'Base:    {base_out.command}')\n"
            "print(f'Evolved: {evolved_out.command}')\n"
        )
    )

    nb = new_notebook(cells=cells)
    nb.metadata.update(
        {
            "colab": {
                "provenance": [],
                "toc_visible": True,
            },
            "accelerator": "GPU",
            "gpuClass": "standard",
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
            },
        }
    )
    return nb


def write_notebook(
    output_path: Path = DEFAULT_OUTPUT,
    repo_owner: str = DEFAULT_REPO_OWNER,
    repo_name: str = DEFAULT_REPO_NAME,
) -> Path:
    """Generate and write the Colab notebook to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = build_notebook(repo_owner=repo_owner, repo_name=repo_name)
    nbformat.validate(nb)
    nbformat.write(nb, str(output_path))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Google Colab notebook for neuro-bash.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--owner", default=DEFAULT_REPO_OWNER)
    parser.add_argument("--repo-name", default=DEFAULT_REPO_NAME)
    args = parser.parse_args()
    out = write_notebook(output_path=args.output, repo_owner=args.owner, repo_name=args.repo_name)
    print(f"Generated valid Colab notebook at {out}")


if __name__ == "__main__":
    main()
