"""End-to-end index tests.

These run on the `hash` embedder so CI needs no network and no model download
(BUILD_PLAN D4). They check pipeline mechanics — incremental behaviour, deletion,
embedder invalidation — not retrieval quality, which is the eval harness's job.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from setu.config import SetuConfig
from setu.index.embedder import HashEmbedder
from setu.index.indexer import Index
from setu.index.manifest import Manifest
from setu.models import FileRecord

SAMPLE = '''
def backoff(attempt):
    """Compute the delay."""
    return 2 ** attempt


class Client:
    def charge(self, amount):
        return amount
'''


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "payments.py").write_text(SAMPLE)
    (tmp_path / "README.md").write_text("# Demo\n\nA payments module.\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.js").write_text("module.exports = 1;\n")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\x00\x00binary")
    return tmp_path


def make_index(root: Path) -> Index:
    cfg = SetuConfig.load(root)
    cfg.embedder = "hash"
    return Index(cfg, embedder=HashEmbedder())


def test_index_and_search(repo: Path) -> None:
    idx = make_index(repo)
    stats = idx.build()

    assert stats.chunks_written > 0
    assert stats.files_indexed == 2  # payments.py + README.md

    hits = idx.search("backoff delay", k=5)
    assert hits
    assert any(h.chunk.symbol == "backoff" for h in hits)

    # The citation contract: every returned range must resolve on disk.
    for hit in hits:
        lines = (repo / hit.chunk.path).read_text().splitlines()
        assert 1 <= hit.chunk.start_line <= hit.chunk.end_line <= len(lines)


def test_excludes_binaries_and_vendor_dirs(repo: Path) -> None:
    idx = make_index(repo)
    idx.build()
    indexed = set(idx.manifest.files)
    assert "node_modules/junk.js" not in indexed
    assert "image.png" not in indexed


def test_reindex_unchanged_is_a_noop(repo: Path) -> None:
    make_index(repo).build()

    idx = make_index(repo)
    stats = idx.build()

    assert stats.unchanged, "re-indexing an untouched repo must write nothing"
    assert stats.files_indexed == 0
    assert stats.files_skipped_unchanged == 2


def test_incremental_update_replaces_only_changed_file(repo: Path) -> None:
    idx = make_index(repo)
    idx.build()
    before = idx.store.count()

    (repo / "src" / "payments.py").write_text(SAMPLE + "\n\ndef refund(x):\n    return -x\n")

    idx2 = make_index(repo)
    stats = idx2.build()

    assert stats.files_indexed == 1
    assert stats.files_skipped_unchanged == 1
    assert stats.chunks_deleted > 0, "old chunks of the changed file must be dropped"
    assert idx2.store.count() > before

    # No stale duplicates of the same symbol left behind.
    symbols = [h.chunk.symbol for h in idx2.search("backoff", k=20) if h.chunk.symbol == "backoff"]
    assert len(symbols) == 1


def test_deleted_file_is_removed_from_index(repo: Path) -> None:
    idx = make_index(repo)
    idx.build()

    (repo / "src" / "payments.py").unlink()

    idx2 = make_index(repo)
    stats = idx2.build()

    assert stats.files_removed == 1
    assert "src/payments.py" not in idx2.manifest.files
    assert all(h.chunk.path != "src/payments.py" for h in idx2.search("backoff", k=20))


def test_changing_embedder_invalidates_the_index(repo: Path) -> None:
    """R3: a stale-dimension index would fail silently, so it must be detected."""
    idx = make_index(repo)
    idx.build()

    cfg = SetuConfig.load(repo)
    idx2 = Index(cfg, embedder=HashEmbedder(dim=128, model="hash-v2"))
    stats = idx2.build()

    assert stats.files_indexed == 2, "a different embedder must force a full rebuild"
    assert idx2.search("backoff", k=3)


def test_manifest_roundtrip_and_diff(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    m = Manifest(embedder_id="hash:hash-v1:256", head_commit="abc")
    m.files["a.py"] = FileRecord(path="a.py", hash="h1", size=10, lang="python", n_chunks=2)
    m.save(path)

    loaded = Manifest.load(path)
    assert loaded.embedder_id == "hash:hash-v1:256"
    assert loaded.files["a.py"].hash == "h1"

    diff = loaded.diff({"a.py": "h2", "b.py": "h3"})
    assert diff.changed == ["a.py"]
    assert diff.added == ["b.py"]
    assert diff.removed == []


def test_corrupt_manifest_degrades_to_full_reindex(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{not json")
    assert Manifest.load(path).files == {}
