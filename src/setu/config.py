"""Configuration: `.setu/config.toml` in the repo root, overridable by env vars."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

SETU_DIR = ".setu"

# Directories that are never worth indexing. Cheap to skip, expensive to embed.
DEFAULT_EXCLUDES = [
    ".git/",
    ".setu/",
    "node_modules/",
    "vendor/",
    "dist/",
    "build/",
    "target/",
    "__pycache__/",
    ".venv/",
    "venv/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".next/",
    ".nuxt/",
    "*.min.js",
    "*.min.css",
    "*.lock",
    "*.map",
    # Text-encoded assets: they pass the binary check but nobody asks questions
    # about SVG path data, and they dominate chunk counts in frontend repos.
    "*.svg",
    "*.ico",
    "*.woff",
    "*.woff2",
    "*.ttf",
    "*.eot",
    "*.snap",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Cargo.lock",
]


@dataclass(slots=True)
class SetuConfig:
    root: Path

    # Embedding
    embedder: str = "local"  # local | voyage | hash
    embed_model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 64

    # Walking
    max_file_bytes: int = 1_000_000
    excludes: list[str] = field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    follow_gitignore: bool = True

    # Chunking
    max_chunk_chars: int = 6_000
    chunk_overlap_chars: int = 400
    min_chunk_chars: int = 40

    @property
    def setu_dir(self) -> Path:
        return self.root / SETU_DIR

    @property
    def db_path(self) -> Path:
        return self.setu_dir / "lance"

    @property
    def manifest_path(self) -> Path:
        return self.setu_dir / "manifest.json"

    @classmethod
    def load(cls, root: Path | str = ".") -> SetuConfig:
        root = Path(root).resolve()
        cfg = cls(root=root)

        config_file = root / SETU_DIR / "config.toml"
        if config_file.exists():
            data = tomllib.loads(config_file.read_text())
            for section in (data, data.get("setu", {})):
                for key, value in section.items():
                    if hasattr(cfg, key) and key != "root":
                        setattr(cfg, key, value)

        # Env overrides win — the escape hatch for CI and one-off runs.
        if v := os.environ.get("SETU_EMBEDDER"):
            cfg.embedder = v
        if v := os.environ.get("SETU_EMBED_MODEL"):
            cfg.embed_model = v

        return cfg


def find_repo_root(start: Path | str = ".") -> Path:
    """Walk up to the nearest `.git` or `.setu`, falling back to `start`."""
    start = Path(start).resolve()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists() or (candidate / SETU_DIR).exists():
            return candidate
    return start
