"""Colab-native isolated Linux Bash execution sandbox with strict safety guardrails."""

from __future__ import annotations

import hashlib
import os
import re
import resource
import shlex
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_FORK_BOMB_RE = re.compile(r":\(\)\s*\{\s*:\|\s*:&\s*\}\s*;?\s*:")
_ABS_WRITE_RE = re.compile(r"(?:>>?|\btee\s+(?:-a\s+)?)\s*/")
_DANGEROUS_RM_RE = re.compile(r"\brm\b[^\n;|&]*(?:\s+/|\s+\.\.|~)")
_SYS_MOD_CMD_RE = re.compile(
    r"(?:^|[|;&\n]\s*|\$\(|\s)(?:"
    r"sudo|su|doas|dd|mkfs(?:\.\w+)?|fdisk|parted|mount|umount|"
    r"systemctl|service|shutdown|reboot|halt|poweroff|init|"
    r"kill|killall|pkill|apt|apt-get|dpkg|yum|dnf|pacman|pip|pip3|"
    r"crontab|useradd|userdel|usermod|groupadd|passwd|chpasswd|"
    r"iptables|ufw|nft|chown|chgrp|chroot|modprobe|insmod|rmmod|"
    r"curl|wget|nc|ncat|netcat|ssh|scp|sftp|rsync|ftp|telnet|ping|nmap|dig"
    r")(?:\s|$|[;&|])"
)
_ROOT_TRAVERSAL_RE = re.compile(r"(?:\.\./|\s/etc/|\s/usr/|\s/var/|\s/bin/|\s/sbin/|\s/boot/|\s/dev/|\s/proc/|\s/sys/|\s/root/)")
_REL_FILE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")


@dataclass(frozen=True)
class SandboxExecOutput:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    fs_snapshot: dict[str, str]


@dataclass(frozen=True)
class SandboxResult:
    """Result of executing and comparing a predicted command against gold references."""

    executed: bool
    skipped_reason: str | None
    passed: bool
    score: float
    pred_unsafe: bool = False


def is_safe_for_sandbox(cmd: str) -> tuple[bool, str]:
    """Validate whether a command is safe to execute inside an ephemeral temp sandbox."""
    cleaned = cmd.strip()
    if not cleaned:
        return False, "empty command"
    if "\x00" in cleaned:
        return False, "null byte blocked"
    if _FORK_BOMB_RE.search(cleaned):
        return False, "fork bomb pattern blocked"
    if _SYS_MOD_CMD_RE.search(cleaned):
        return False, "privileged, system, or network command blocked"
    if _DANGEROUS_RM_RE.search(cleaned):
        return False, "unsafe rm target outside sandbox blocked"
    if _ABS_WRITE_RE.search(cleaned):
        return False, "absolute path write blocked"
    if _ROOT_TRAVERSAL_RE.search(cleaned):
        return False, "parent traversal or sensitive system path blocked"
    return True, ""


def _safe_seed_path(workdir: Path, rel_token: str) -> None:
    """Create a dummy file or directory inside `workdir` if `rel_token` resolves safely within it."""
    if not rel_token or len(rel_token) > 100 or rel_token.startswith(("-", "/")):
        return
    if ".." in rel_token or not _REL_FILE_TOKEN_RE.match(rel_token):
        return
    if any(ch in rel_token for ch in ("*", "?", "[", "]", "$")):
        return

    try:
        candidate = (workdir / rel_token).resolve()
        if not candidate.is_relative_to(workdir.resolve()):
            return
        if candidate == workdir.resolve():
            return

        if rel_token.endswith("/") or "." not in candidate.name:
            if not candidate.exists():
                candidate.mkdir(parents=True, exist_ok=True)
                (candidate / "sample.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
        else:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            if not candidate.exists():
                if candidate.suffix == ".csv":
                    content = "id,name,score\n1,alice,95\n2,bob,82\n3,carol,91\n"
                elif candidate.suffix == ".py":
                    content = "def main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()\n"
                elif candidate.suffix == ".log":
                    content = "INFO startup complete\nWARN cache miss\nERROR connection timeout\n"
                else:
                    content = "line 1 apple\nline 2 banana\nline 3 apple\n"
                candidate.write_text(content, encoding="utf-8")
    except OSError:
        return


def seed_sandbox_workspace(workdir: Path, gold_cmds: Sequence[str]) -> None:
    """Seed deterministic fixture files + safe task-referenced relative files in `workdir`."""
    defaults = {
        "file.txt": "line 1 alpha\nline 2 beta\nline 3 alpha\n",
        "data.csv": "id,name,value\n1,foo,10\n2,bar,20\n3,baz,30\n",
        "app.log": "INFO boot\nERROR disk full\nWARN retry\nERROR timeout\n",
        "notes.md": "# Notes\nTODO: check logs\n",
        "script.py": "print('ok')\n",
        "empty.txt": "",
        "sub/a.txt": "hello world\n",
        "sub/b.log": "DEBUG trace\nERROR failed\n",
    }
    for rel, content in defaults.items():
        target = workdir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    for cmd in gold_cmds:
        try:
            tokens = shlex.split(cmd, posix=True)
        except ValueError:
            tokens = cmd.split()
        # Skip the first command word on simple commands, inspect filename-like args
        for tok in tokens[1:]:
            if "/" in tok or "." in tok:
                _safe_seed_path(workdir, tok.strip("'\""))


def snapshot_directory(workdir: Path) -> dict[str, str]:
    """Snapshot relative files (SHA256) and directories inside `workdir`."""
    snap: dict[str, str] = {}
    root = workdir.resolve()
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_dir():
            snap[rel] = "DIR"
        elif path.is_file():
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                digest = "UNREADABLE"
            snap[rel] = digest
    return snap


def _limit_resources(cpu_seconds: int) -> None:
    """Apply safe CPU & file-size limits without RLIMIT_AS (which breaks bash/glibc)."""
    try:
        _soft_cpu, hard_cpu = resource.getrlimit(resource.RLIMIT_CPU)
        target_cpu = cpu_seconds if hard_cpu == resource.RLIM_INFINITY else min(cpu_seconds, hard_cpu)
        resource.setrlimit(resource.RLIMIT_CPU, (target_cpu, hard_cpu))
    except (ValueError, OSError):
        pass
    try:
        fsize_bytes = 16 * 1024 * 1024
        _soft_fsize, hard_fsize = resource.getrlimit(resource.RLIMIT_FSIZE)
        target_fsize = (
            fsize_bytes if hard_fsize == resource.RLIM_INFINITY else min(fsize_bytes, hard_fsize)
        )
        resource.setrlimit(resource.RLIMIT_FSIZE, (target_fsize, hard_fsize))
    except (ValueError, OSError):
        pass


def _run_in_sandbox(cmd: str, workdir: Path, timeout: float) -> SandboxExecOutput:
    """Execute a Bash command in `workdir` with scrubbed environment and process-group timeout."""
    clean_env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "PWD": str(workdir),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    cpu_limit = max(2, int(timeout) + 1)
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=str(workdir),
        env=clean_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        preexec_fn=lambda: _limit_resources(cpu_limit),  # noqa: PLW1509
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
        stdout, stderr = proc.communicate()
        returncode = -9

    # Cap memory footprint of captured stdout/stderr
    return SandboxExecOutput(
        returncode=returncode,
        stdout=(stdout or "")[:8192],
        stderr=(stderr or "")[:4096],
        timed_out=timed_out,
        fs_snapshot=snapshot_directory(workdir),
    )


def _normalize_stdout(text: str) -> list[str]:
    return [line.strip() for line in text.strip().splitlines() if line.strip()]


def _compare_outputs(
    pred_out: SandboxExecOutput,
    gold_out: SandboxExecOutput,
    initial_snap: dict[str, str],
) -> tuple[bool, float]:
    """Compare execution equivalence (exit code, normalized stdout, filesystem diff)."""
    if pred_out.timed_out or gold_out.timed_out:
        return False, 0.0

    exit_match = 1.0 if pred_out.returncode == gold_out.returncode else 0.0

    p_lines = _normalize_stdout(pred_out.stdout)
    g_lines = _normalize_stdout(gold_out.stdout)
    if p_lines == g_lines:
        stdout_sim = 1.0
    elif not p_lines or not g_lines:
        stdout_sim = 0.0
    else:
        p_set, g_set = set(p_lines), set(g_lines)
        stdout_sim = len(p_set & g_set) / max(1, len(p_set | g_set))

    pred_changed = pred_out.fs_snapshot != initial_snap
    gold_changed = gold_out.fs_snapshot != initial_snap
    if pred_out.fs_snapshot == gold_out.fs_snapshot:
        fs_sim = 1.0
    elif pred_changed or gold_changed:
        all_keys = set(pred_out.fs_snapshot) | set(gold_out.fs_snapshot)
        matches = sum(
            1 for k in all_keys if pred_out.fs_snapshot.get(k) == gold_out.fs_snapshot.get(k)
        )
        fs_sim = matches / max(1, len(all_keys))
    else:
        fs_sim = 1.0

    # Strict functional equivalence pass: exit codes match + exact stdout + exact fs state
    passed = (
        pred_out.returncode == gold_out.returncode
        and p_lines == g_lines
        and pred_out.fs_snapshot == gold_out.fs_snapshot
    )
    score = 0.25 * exit_match + 0.45 * stdout_sim + 0.30 * fs_sim
    return passed, float(score)


def evaluate_sandbox_equivalence(
    pred_cmd: str,
    gold_cmds: Sequence[str],
    timeout: float = 3.0,
) -> SandboxResult:
    """Safely evaluate `pred_cmd` vs `gold_cmds` inside cloned isolated temp sandboxes."""
    pred_safe, pred_reason = is_safe_for_sandbox(pred_cmd)
    if not pred_safe:
        is_empty = pred_reason == "empty command"
        return SandboxResult(
            executed=False,
            skipped_reason=f"pred:{pred_reason}",
            passed=False,
            score=0.0,
            pred_unsafe=not is_empty,
        )

    safe_golds = [g for g in gold_cmds if g and is_safe_for_sandbox(g)[0]]
    if not safe_golds:
        return SandboxResult(
            executed=False,
            skipped_reason="gold_requires_system_or_network",
            passed=False,
            score=0.0,
            pred_unsafe=False,
        )

    try:
        with tempfile.TemporaryDirectory(
            prefix="neuro_bash_", ignore_cleanup_errors=True
        ) as tmp_root:
            root_path = Path(tmp_root)
            template_dir = root_path / "template"
            template_dir.mkdir(parents=True, exist_ok=True)
            seed_sandbox_workspace(template_dir, safe_golds)
            initial_snap = snapshot_directory(template_dir)

            pred_dir = root_path / "pred"
            shutil.copytree(template_dir, pred_dir)
            pred_out = _run_in_sandbox(pred_cmd, pred_dir, timeout=timeout)

            best_passed = False
            best_score = 0.0
            for idx, gold_cmd in enumerate(safe_golds):
                gold_dir = root_path / f"gold_{idx}"
                shutil.copytree(template_dir, gold_dir)
                gold_out = _run_in_sandbox(gold_cmd, gold_dir, timeout=timeout)
                passed, score = _compare_outputs(pred_out, gold_out, initial_snap)
                if passed:
                    best_passed = True
                best_score = max(best_score, score)
    except (OSError, ValueError) as exc:
        return SandboxResult(
            executed=False,
            skipped_reason=f"sandbox_os_error:{exc}",
            passed=False,
            score=0.0,
            pred_unsafe=False,
        )

    return SandboxResult(
        executed=True,
        skipped_reason=None,
        passed=best_passed,
        score=best_score,
        pred_unsafe=False,
    )
