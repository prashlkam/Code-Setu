"""Index orchestration: walk -> chunk -> embed -> store, incrementally."""

from __future__ import annotations

from collections.abc import Callable

from setu.chunk import chunk_file
from setu.config import SetuConfig
from setu.index.embedder import Embedder, build_embedder, embedder_id
from setu.index.manifest import IndexDiff, Manifest
from setu.index.store import LanceStore
from setu.models import Chunk, FileRecord, IndexStats, SearchHit
from setu.repo.gitmeta import head_commit
from setu.repo.walk import WalkedFile, walk_repo

ProgressFn = Callable[[str, int, int], None]


class Index:
    """The repository index. Owns the embedder, store, and manifest together
    because they must stay consistent with each other or search silently breaks."""

    def __init__(self, cfg: SetuConfig, embedder: Embedder | None = None) -> None:
        self.cfg = cfg
        self.embedder = embedder or build_embedder(cfg.embedder, cfg.embed_model)
        self.manifest = Manifest.load(cfg.manifest_path)
        self.store = LanceStore(cfg.db_path, self.embedder.dim)

    # ------------------------------------------------------------------ #

    def build(self, *, full: bool = False, progress: ProgressFn | None = None) -> IndexStats:
        cfg = self.cfg
        stats = IndexStats()

        files, errors = walk_repo(cfg)
        stats.files_scanned = len(files)
        stats.errors.extend(errors)

        current = {f.path: f.hash for f in files}
        eid = embedder_id(self.embedder)

        # A changed embedder invalidates every stored vector (R3). Detecting this
        # here is what stops a dimension mismatch surfacing as bad search results
        # much later, where it would be near-impossible to diagnose.
        if full or self.manifest.invalidated_by(eid):
            self.store.reset()
            self.manifest = Manifest()

        diff = self.manifest.diff(current)

        if diff.removed:
            stats.chunks_deleted += self.store.delete_paths(diff.removed)
            for path in diff.removed:
                self.manifest.files.pop(path, None)
            stats.files_removed = len(diff.removed)

        if diff.changed:
            # Re-index means delete-then-add; stale chunks from the old revision
            # must not survive, or the tool cites lines that no longer exist.
            stats.chunks_deleted += self.store.delete_paths(diff.changed)

        stats.files_skipped_unchanged = len(diff.unchanged)
        by_path = {f.path: f for f in files}
        dirty = [by_path[p] for p in diff.dirty]

        if dirty:
            commit = head_commit(cfg.root)
            stats.chunks_written = self._index_files(dirty, commit, stats, progress)
            stats.files_indexed = len(dirty)

        self.manifest.embedder_id = eid
        self.manifest.head_commit = head_commit(cfg.root)
        self.manifest.save(cfg.manifest_path)
        return stats

    def _index_files(
        self,
        files: list[WalkedFile],
        commit: str,
        stats: IndexStats,
        progress: ProgressFn | None,
    ) -> int:
        cfg = self.cfg
        batch: list[Chunk] = []
        written = 0

        def flush() -> None:
            nonlocal batch, written
            if not batch:
                return
            vectors = self.embedder.encode([c.embed_text() for c in batch])
            written += self.store.upsert(batch, vectors)
            batch = []

        for i, wf in enumerate(files, start=1):
            if progress:
                progress(wf.path, i, len(files))
            try:
                chunks = chunk_file(
                    wf.text,
                    wf.path,
                    wf.lang,
                    max_chars=cfg.max_chunk_chars,
                    overlap_chars=cfg.chunk_overlap_chars,
                    min_chars=cfg.min_chunk_chars,
                )
            except Exception as exc:  # a bad file must not abort the whole index
                stats.errors.append(f"{wf.path}: chunking failed: {exc}")
                continue

            for chunk in chunks:
                chunk.file_hash = wf.hash
                chunk.commit = commit

            self.manifest.files[wf.path] = FileRecord(
                path=wf.path, hash=wf.hash, size=wf.size, lang=wf.lang, n_chunks=len(chunks)
            )

            batch.extend(chunks)
            if len(batch) >= cfg.batch_size:
                flush()

        flush()
        return written

    # ------------------------------------------------------------------ #

    def search(self, query: str, k: int = 8, where: str | None = None) -> list[SearchHit]:
        vector = self.embedder.encode([query])[0]
        return self.store.search(vector, k, where=where)

    def status(self) -> dict[str, object]:
        return {
            "root": str(self.cfg.root),
            "embedder": embedder_id(self.embedder),
            "files": len(self.manifest.files),
            "chunks": self.store.count(),
            "head_commit": self.manifest.head_commit[:8],
            "updated_at": self.manifest.updated_at,
        }


__all__ = ["Index", "IndexDiff", "IndexStats"]
