"""Optional local Linux evaluator using MIT-CSAIL's official Docker `icalfa` harness."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


def evaluate_file_with_icalfa(predictions_path: Path) -> dict[str, float | int]:
    """Score exported predictions JSON using `icalfa.submit_command` inside Docker."""
    try:
        from icalfa import submit_command  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "The `icalfa` package is not installed in this environment.\n"
            "Install it locally on Linux with Docker available via:\n"
            "  pip install icalfa datasets tqdm"
        ) from exc

    rows = json.loads(predictions_path.read_text(encoding="utf-8"))
    passed = 0
    total = len(rows)
    for row in rows:
        idx = int(row["index"])
        cmd = str(row["pred"])
        try:
            score = int(submit_command(index=idx, command=cmd))
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"[Task {idx}] icalfa error: {exc}")
            score = 0
        passed += score

    acc = passed / max(1, total)
    return {"total": total, "passed": passed, "accuracy": acc}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate exported predictions JSON against official InterCode-ALFA Docker harness."
    )
    parser.add_argument("--baseline", type=Path, required=True, help="Path to predictions_baseline.json")
    parser.add_argument("--evolved", type=Path, default=None, help="Optional path to predictions_evolved.json")
    args = parser.parse_args()

    if shutil.which("docker") is None:
        raise SystemExit("Docker binary not found in PATH.")
    docker_ok = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    if docker_ok.returncode != 0:
        raise SystemExit(f"Docker daemon is not accessible:\n{docker_ok.stderr}")

    base_res = evaluate_file_with_icalfa(args.baseline)
    print(f"Baseline (InterCode-ALFA Docker): {base_res}")

    if args.evolved is not None:
        evo_res = evaluate_file_with_icalfa(args.evolved)
        print(f"Evolved  (InterCode-ALFA Docker): {evo_res}")
        print(f"Delta Accuracy: {evo_res['accuracy'] - base_res['accuracy']:+.4f}")


if __name__ == "__main__":
    main()
