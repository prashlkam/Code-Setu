"""Core data contracts.

These mirror BUILD_PLAN.md section 4. The line-range convention is load-bearing:
`start_line` and `end_line` are **1-based and inclusive**, because that is what the
CLI prints, what the answer engine cites, and what the eval harness scores. An
off-by-one here is a silent correctness bug in the tool's headline feature.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

ChunkKind = Literal[
    "function",
    "method",
    "class",
    "class_outline",
    "module_preamble",
    "block",
    "prose",
]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


@dataclass(slots=True)
class Chunk:
    """One semantically whole piece of code, and where it came from."""

    path: str  # repo-relative, POSIX separators
    lang: str
    kind: ChunkKind
    text: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    start_byte: int
    end_byte: int
    symbol: str = ""
    symbol_path: str = ""
    signature: str = ""
    doc: str = ""
    part: int = 1
    n_parts: int = 1
    file_hash: str = ""
    commit: str = ""

    @property
    def content_hash(self) -> str:
        return sha256(self.text)

    @property
    def id(self) -> str:
        """Content-addressed identity (BUILD_PLAN D6).

        Re-indexing an unchanged symbol produces the same id, which is what makes
        incremental re-index a no-op rather than a rewrite.
        """
        basis = f"{self.path}\x00{self.symbol_path}\x00{self.part}\x00{self.content_hash}"
        return sha256(basis)[:16]

    @property
    def location(self) -> str:
        """The citation string: `path:start-end`."""
        if self.start_line == self.end_line:
            return f"{self.path}:{self.start_line}"
        return f"{self.path}:{self.start_line}-{self.end_line}"

    def embed_text(self) -> str:
        """What actually gets embedded (BUILD_PLAN 4.2).

        Embedding raw code alone throws away the path and symbol signal that
        engineers search by, so both are prefixed onto the body.
        """
        header = [f"{self.path} · {self.lang}"]
        if self.symbol_path:
            header.append(f"{self.symbol_path} ({self.kind})")
        else:
            header.append(f"({self.kind})")
        if self.signature:
            header.append(self.signature)
        if self.doc:
            header.append(self.doc)
        return "\n".join(header) + "\n---\n" + self.text


@dataclass(slots=True)
class FileRecord:
    """A file as the manifest knows it — the unit of incremental re-index."""

    path: str
    hash: str
    size: int
    lang: str
    n_chunks: int = 0


@dataclass(slots=True)
class SearchHit:
    chunk: Chunk
    score: float
    # Populated once hybrid retrieval lands (M2); dense-only until then.
    dense_score: float | None = None
    keyword_score: float | None = None


@dataclass(slots=True)
class IndexStats:
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped_unchanged: int = 0
    files_removed: int = 0
    chunks_written: int = 0
    chunks_deleted: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def unchanged(self) -> bool:
        return (
            self.files_indexed == 0
            and self.files_removed == 0
            and self.chunks_written == 0
        )
