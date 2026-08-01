"""Minimal git metadata. Setu works on non-git directories too, so every call
here degrades to an empty string rather than raising."""

from __future__ import annotations

import subprocess
from pathlib import Path


def head_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def is_git_repo(root: Path) -> bool:
    return (root / ".git").exists()
