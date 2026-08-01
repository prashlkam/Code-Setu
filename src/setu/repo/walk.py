"""Repository file discovery.

Deciding what *not* to index is most of the work here: a monorepo's `node_modules`
will happily dominate the chunk count and the embedding bill while contributing
nothing an engineer would ever ask about.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pathspec

from setu.config import SetuConfig
from setu.models import sha256

# Extension -> tree-sitter language name. Anything not listed still gets indexed,
# via the line-window fallback chunker, as long as it looks like text.
EXT_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".rb": "ruby",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".php": "php",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "bash",
    ".bash": "bash",
    ".lua": "lua",
    ".md": "markdown",
    ".markdown": "markdown",
    ".mdx": "markdown",
}

# Extensions we index as prose rather than code.
PROSE_LANGS = {"markdown"}


@dataclass(slots=True)
class WalkedFile:
    path: str  # repo-relative, POSIX
    abs_path: Path
    lang: str
    size: int
    hash: str
    text: str


def detect_lang(path: Path) -> str:
    return EXT_LANG.get(path.suffix.lower(), "text")


def _load_gitignore(root: Path) -> pathspec.PathSpec | None:
    patterns: list[str] = []
    for name in (".gitignore", ".setuignore"):
        f = root / name
        if f.exists():
            patterns.extend(f.read_text(errors="replace").splitlines())
    if not patterns:
        return None
    return pathspec.PathSpec.from_lines("gitwildmatch", patterns)


def _looks_binary(data: bytes) -> bool:
    """A NUL byte in the first 8KB is the cheap, reliable binary tell."""
    return b"\x00" in data[:8192]


def _is_excluded_dir(rel: str, excludes: pathspec.PathSpec, gitignore: pathspec.PathSpec | None) -> bool:
    # Directory patterns are matched with a trailing slash so `node_modules/`
    # matches the directory itself, not just paths beneath it.
    candidate = rel + "/"
    return excludes.match_file(candidate) or bool(gitignore and gitignore.match_file(candidate))


def walk_repo(cfg: SetuConfig) -> tuple[list[WalkedFile], list[str]]:
    """Return (indexable files, non-fatal error messages).

    Directories are pruned *during* traversal rather than filtered afterwards.
    That distinction is the difference between a usable tool and an unusable one
    on a real repo: a `node_modules` with 144k files costs nothing if you never
    descend into it, and minutes if you enumerate it first and discard later.
    """
    root = cfg.root
    errors: list[str] = []
    files: list[WalkedFile] = []

    gitignore = _load_gitignore(root) if cfg.follow_gitignore else None
    excludes = pathspec.PathSpec.from_lines("gitwildmatch", cfg.excludes)

    candidates: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(root).as_posix()

        # Mutating `dirnames` in place is what tells os.walk not to descend.
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not _is_excluded_dir(
                f"{rel_dir}/{d}" if rel_dir != "." else d, excludes, gitignore
            )
            and not (current / d).is_symlink()
        )
        candidates.extend(current / name for name in sorted(filenames))

    for abs_path in candidates:
        if not abs_path.is_file() or abs_path.is_symlink():
            continue

        rel = abs_path.relative_to(root).as_posix()
        if excludes.match_file(rel) or (gitignore and gitignore.match_file(rel)):
            continue

        try:
            size = abs_path.stat().st_size
            if size == 0 or size > cfg.max_file_bytes:
                continue
            raw = abs_path.read_bytes()
            if _looks_binary(raw):
                continue
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue  # not text we can chunk; not an error worth reporting
        except OSError as exc:
            errors.append(f"{rel}: {exc}")
            continue

        files.append(
            WalkedFile(
                path=rel,
                abs_path=abs_path,
                lang=detect_lang(abs_path),
                size=size,
                hash=sha256(text),
                text=text,
            )
        )

    return files, errors
