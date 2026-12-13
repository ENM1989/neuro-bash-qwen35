# Neuro-Bash: Neuroevolutionary Fine-Tuning of Qwen 3.5 on Linux Commands

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ENM1989/neuro-bash-qwen35/blob/main/notebooks/neuro_bash_colab.ipynb)

Fine-tunes compact **Qwen 3.5** models (`Qwen/Qwen3.5-0.8B` default, `Qwen/Qwen3.5-2B` optional) to generate Linux/Bash commands more accurately than the unmodified base model using **backpropagation-free neuroevolution** (**Antithetic LoRA Evolution Strategies** and **EGGROLL** low-rank full-layer perturbations).

Progress is evaluated strictly against **MIT-CSAIL's `westenfelder/NL2SH-ALFA`** benchmark (NAACL 2025 — 600 manually verified test tasks stratified across Easy, Medium, and Hard with dual ground-truth commands `bash` & `bash2`).

---

## Colab Setup (Private GitHub Repo)

1. Open the notebook via Colab's GitHub integration:
   `https://colab.research.google.com/github/ENM1989/neuro-bash-qwen35/blob/main/notebooks/neuro_bash_colab.ipynb`
   *(Enable "Include private repos" when authenticating GitHub in Colab.)*
2. Select **Runtime → Change runtime type → L4 GPU** (24 GB VRAM; also runs on T4 or A100).
3. Add a **read-only GitHub Personal Access Token** (with `repo` read access to `ENM1989/neuro-bash-qwen35`) in Colab's left-sidebar **Secrets (🔑)** under the name `GITHUB_TOKEN` (if omitted, Cell 2 prompts via `getpass`).
4. Run a quick smoke test first (`GENERATIONS=5`, `TEST_LIMIT=50`) or run the full 600-task benchmark (`TEST_LIMIT=0`, `GENERATIONS=60`).

---

## Agent / Local Sync Workflow

The notebook `notebooks/neuro_bash_colab.ipynb` is generated programmatically from `scripts/build_notebook.py`. To rebuild, validate, commit, and push updates to GitHub (so Colab automatically pulls them on next run):

```bash
# Dry-run: rebuild notebook and validate nbformat schema + Python cell AST
python scripts/sync_colab.py --dry-run

# Commit and push changes to GitHub
python scripts/sync_colab.py --push --commit-message "Update evolution strategy"
```

---

## Neuroevolutionary Algorithms

- **`lora_es` (Primary — Antithetic LoRA OpenAI-ES)**:
  - Attaches PEFT LoRA adapters exclusively to Qwen 3.5's language-model linear projections (excluding vision encoder modules and `lm_head`).
  - Maintains a `float32` master copy of trainable parameters to eliminate `bfloat16` rounding drift.
  - Uses zero-extra-VRAM **seed-replay antithetic perturbations** (`master ± sigma * eps(seed)`), OpenAI-ES centered-rank fitness shaping, and a `float32` AdamW-style updater without autograd.
- **`eggroll` (Optional — EGGROLL Low-Rank Full-Layer ES)**:
  - Perturbs discovered 2D language-model linear layers directly with seed-deterministic rank-`k` matrices `ΔW = (sigma / sqrt(k)) * U @ V^T` and antithetic pairs.

---

## Benchmark & Evaluation (`NL2SH-ALFA`)

- **Strict Leakage Filtering**: Normalizes and removes any `train` tasks overlapping with the 600 `test` tasks before splitting into `evo_train` and stratified `evo_val` (`150` tasks).
- **Colab-Native Multi-Metric Suite**:
  1. **Bash AST F1** (`bashlex` AST command/flag/pipe/argument F1 against `max(bash, bash2)`).
  2. **GNU Bash Syntax Validity** (`bash -n`).
  3. **Safe Isolated Sandbox Equivalence** (runs safe tasks in cloned temp directories with fixture files and compares exit code, stdout, and filesystem SHA256 diff).
  4. **Canonical Exact Match** (against `bash` or `bash2`).
  5. **Stratified Easy / Medium / Hard breakdown** + **Paired Bootstrap 95% CI** & **McNemar significance test**.
- **Optional Local Docker Evaluation**: The notebook exports `predictions_baseline.json` and `predictions_evolved.json`. Run `scripts/eval_icalfa_docker.py` on a local Linux machine with Docker to score them with MIT-CSAIL's official `icalfa` harness.
