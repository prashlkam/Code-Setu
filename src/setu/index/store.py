"""Vector storage.

Everything LanceDB-specific lives behind `VectorStore` so the Phase 3 move to
pgvector (for clients who want the index inside their own Postgres) is a new
implementation rather than a rewrite (BUILD_PLAN D2, R8).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa

from setu.models import Chunk, SearchHit

TABLE = "chunks"


def _schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), dim)),
            pa.field("path", pa.string()),
            pa.field("lang", pa.string()),
            pa.field("kind", pa.string()),
            pa.field("symbol", pa.string()),
            pa.field("symbol_path", pa.string()),
            pa.field("signature", pa.string()),
            pa.field("doc", pa.string()),
            pa.field("start_line", pa.int32()),
            pa.field("end_line", pa.int32()),
            pa.field("start_byte", pa.int32()),
            pa.field("end_byte", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("content_hash", pa.string()),
            pa.field("file_hash", pa.string()),
            pa.field("commit", pa.string()),
            pa.field("part", pa.int32()),
            pa.field("n_parts", pa.int32()),
        ]
    )


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _row_to_chunk(row: dict[str, Any]) -> Chunk:
    return Chunk(
        path=row["path"],
        lang=row["lang"],
        kind=row["kind"],
        text=row["text"],
        start_line=int(row["start_line"]),
        end_line=int(row["end_line"]),
        start_byte=int(row["start_byte"]),
        end_byte=int(row["end_byte"]),
        symbol=row["symbol"],
        symbol_path=row["symbol_path"],
        signature=row["signature"],
        doc=row["doc"],
        part=int(row["part"]),
        n_parts=int(row["n_parts"]),
        file_hash=row["file_hash"],
        commit=row["commit"],
    )


def _table_names(db: Any) -> set[str]:
    """LanceDB is pre-1.0 and this call has already changed shape (R8): older
    versions return a plain list, 0.36 returns a paginated response object."""
    result = db.list_tables()
    if hasattr(result, "tables"):
        return set(result.tables)
    return set(result)


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> int: ...
    def delete_paths(self, paths: list[str]) -> int: ...
    def search(self, vector: np.ndarray, k: int, where: str | None = None) -> list[SearchHit]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...


class LanceStore:
    def __init__(self, path: Path, dim: int) -> None:
        import lancedb

        self.path = path
        self.dim = dim
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(path))
        self._table = None

    def _open(self, create: bool = True):
        if self._table is not None:
            return self._table
        names = _table_names(self._db)
        if TABLE in names:
            self._table = self._db.open_table(TABLE)
        elif create:
            self._table = self._db.create_table(TABLE, schema=_schema(self.dim))
        return self._table

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> int:
        if not chunks:
            return 0
        if vectors.shape != (len(chunks), self.dim):
            raise ValueError(
                f"vector shape {vectors.shape} does not match "
                f"({len(chunks)}, {self.dim}) — embedder/index mismatch"
            )

        table = self._open()
        rows = [
            {
                "id": c.id,
                "vector": vectors[i].tolist(),
                "path": c.path,
                "lang": c.lang,
                "kind": c.kind,
                "symbol": c.symbol,
                "symbol_path": c.symbol_path,
                "signature": c.signature,
                "doc": c.doc,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "start_byte": c.start_byte,
                "end_byte": c.end_byte,
                "text": c.text,
                "content_hash": c.content_hash,
                "file_hash": c.file_hash,
                "commit": c.commit,
                "part": c.part,
                "n_parts": c.n_parts,
            }
            for i, c in enumerate(chunks)
        ]
        table.add(rows)
        return len(rows)

    def delete_paths(self, paths: list[str]) -> int:
        """Delete-by-path is the unit of incremental update: a changed file has all
        its chunks dropped, then re-added. Symbol-level diffing would be finer but
        would have to handle renames, which path-level deletion gets for free."""
        if not paths:
            return 0
        table = self._open(create=False)
        if table is None:
            return 0

        before = table.count_rows()
        # Chunked to keep the predicate well under any SQL length limit.
        for i in range(0, len(paths), 200):
            batch = ", ".join(_sql_quote(p) for p in paths[i : i + 200])
            table.delete(f"path IN ({batch})")
        return before - table.count_rows()

    def search(self, vector: np.ndarray, k: int, where: str | None = None) -> list[SearchHit]:
        table = self._open(create=False)
        if table is None or table.count_rows() == 0:
            return []

        query = table.search(vector.tolist()).metric("cosine").limit(k)
        if where:
            query = query.where(where)

        hits: list[SearchHit] = []
        for row in query.to_list():
            # cosine `_distance` is 1 - similarity; report similarity.
            score = 1.0 - float(row.get("_distance", 1.0))
            hits.append(SearchHit(chunk=_row_to_chunk(row), score=score, dense_score=score))
        return hits

    def count(self) -> int:
        table = self._open(create=False)
        return table.count_rows() if table is not None else 0

    def reset(self) -> None:
        if TABLE in _table_names(self._db):
            self._db.drop_table(TABLE)
        self._table = None
