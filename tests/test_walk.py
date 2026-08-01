"""Repo-walk tests: what gets indexed, and more importantly what doesn't."""

from __future__ import annotations

from pathlib import Path

from setu.config import SetuConfig, find_repo_root
from setu.repo.walk import detect_lang, walk_repo


def build_repo(root: Path) -> None:
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("def main():\n    pass\n")
    (root / "src" / "ui.tsx").write_text("export const App = () => null;\n")
    (root / "README.md").write_text("# Hi\n")
    (root / ".gitignore").write_text("secrets/\n*.log\n")

    (root / "secrets").mkdir()
    (root / "secrets" / "key.py").write_text("KEY = 'x'\n")
    (root / "debug.log").write_text("noise\n")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.js").write_text("x\n")
    (root / "app.min.js").write_text("var a=1;\n")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (root / "empty.py").write_text("")


def test_walk_respects_gitignore_and_excludes(tmp_path: Path) -> None:
    build_repo(tmp_path)
    files, errors = walk_repo(SetuConfig.load(tmp_path))
    paths = {f.path for f in files}

    assert {"src/app.py", "src/ui.tsx", "README.md"} <= paths
    assert "secrets/key.py" not in paths, "gitignored directory must be skipped"
    assert "debug.log" not in paths, "gitignored glob must be skipped"
    assert "node_modules/dep.js" not in paths
    assert "app.min.js" not in paths
    assert "blob.bin" not in paths, "binary files must be skipped"
    assert "empty.py" not in paths, "empty files carry no signal"
    assert errors == []


def test_language_detection() -> None:
    assert detect_lang(Path("a.py")) == "python"
    assert detect_lang(Path("a.tsx")) == "tsx"
    assert detect_lang(Path("a.ts")) == "typescript"
    assert detect_lang(Path("a.go")) == "go"
    assert detect_lang(Path("a.unknown")) == "text"


def test_oversized_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "big.py").write_text("x = 1\n" * 100_000)
    cfg = SetuConfig.load(tmp_path)
    cfg.max_file_bytes = 1000
    files, _ = walk_repo(cfg)
    assert not any(f.path == "big.py" for f in files)


def test_hashes_are_content_based(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "b.py").write_text("x = 1\n")
    files, _ = walk_repo(SetuConfig.load(tmp_path))
    assert len({f.hash for f in files}) == 1, "identical content must hash identically"


def test_find_repo_root_walks_up(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    assert find_repo_root(nested) == tmp_path.resolve()
