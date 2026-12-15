"""Automated Colab sync CLI: rebuilds & validates notebook, initializes/pushes GitHub repo."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_notebook import DEFAULT_REPO_NAME, DEFAULT_REPO_OWNER, write_notebook


def validate_notebook_cells(nb_path: Path) -> int:
    """Validate nbformat schema and parse every Python code cell (stripping shell/IPython magics)."""
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)

    code_cell_count = 0
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        code_cell_count += 1
        cleaned_lines: list[str] = []
        for line in cell.source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("!", "%")):
                cleaned_lines.append("")
            else:
                cleaned_lines.append(line)
        source = "\n".join(cleaned_lines)
        try:
            ast.parse(source, filename=f"{nb_path.name}#cell-{idx}")
        except SyntaxError as exc:
            raise SyntaxError(f"Syntax error in notebook cell {idx}: {exc}") from exc
    return code_cell_count


def _run(cmd: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        check=check,
        text=True,
        capture_output=capture,
    )


def ensure_github_repo(owner: str, repo_name: str, private: bool) -> None:
    """Initialize git repo if needed and create GitHub remote via `gh` if absent."""
    git_dir = REPO_ROOT / ".git"
    if not git_dir.exists():
        _run(["git", "init", "-b", "main"])

    remote_check = _run(["git", "remote", "get-url", "origin"], check=False, capture=True)
    if remote_check.returncode == 0 and remote_check.stdout.strip():
        return

    slug = f"{owner}/{repo_name}"
    view = _run(["gh", "repo", "view", slug], check=False, capture=True)
    if view.returncode == 0:
        _run(["git", "remote", "add", "origin", f"https://github.com/{slug}.git"])
        return

    vis_flag = "--private" if private else "--public"
    _run(["gh", "repo", "create", slug, vis_flag, "--source", ".", "--remote", "origin"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build, validate, and sync the neuro-bash Google Colab repository."
    )
    parser.add_argument("--owner", default=DEFAULT_REPO_OWNER)
    parser.add_argument("--repo-name", default=DEFAULT_REPO_NAME)
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dry-run", action="store_true", help="Only build and validate notebook.")
    parser.add_argument("--init-repo", action="store_true", help="Create remote repo if missing.")
    parser.add_argument("--push", action="store_true", help="Stage, commit, and push to origin/main.")
    parser.add_argument(
        "--commit-message",
        default="Update Colab notebook and neuro-bash pipeline",
        help="Git commit message when --push is set.",
    )
    args = parser.parse_args()

    nb_path = REPO_ROOT / "notebooks" / "neuro_bash_colab.ipynb"
    write_notebook(output_path=nb_path, repo_owner=args.owner, repo_name=args.repo_name)
    code_cells = validate_notebook_cells(nb_path)
    print(f"Validated {nb_path} ({code_cells} code cells passed AST & nbformat checks).")

    colab_url = (
        f"https://colab.research.google.com/github/"
        f"{args.owner}/{args.repo_name}/blob/main/notebooks/neuro_bash_colab.ipynb"
    )

    if args.dry_run:
        print(f"Dry-run complete. Colab URL: {colab_url}")
        return

    if args.init_repo:
        ensure_github_repo(owner=args.owner, repo_name=args.repo_name, private=args.private)

    if args.push:
        _run(["git", "add", "-A"])
        status = _run(["git", "status", "--porcelain"], capture=True)
        if status.stdout.strip():
            _run(["git", "commit", "-m", args.commit_message])
        else:
            print("Working tree clean; checking unpushed commits.")
        _run(["git", "push", "-u", "origin", "main"])
        print(f"Pushed to https://github.com/{args.owner}/{args.repo_name}")

    print(f"Colab URL: {colab_url}")


if __name__ == "__main__":
    main()
