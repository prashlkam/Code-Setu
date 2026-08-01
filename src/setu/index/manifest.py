"""The file manifest — what makes re-indexing incremental instead of a rebuild.

Diffing a fresh walk against the manifest classifies every file as added, changed,
removed, or unchanged. Only the first three cost anything. This is the mechanism
behind the proposal's "no manual re-indexing ritual" goal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from setu.models import FileRecord

MANIFEST_VERSION = 1


@dataclass(slots=True)
class IndexDiff:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)

    @property
    def dirty(self) -> list[str]:
        return [*self.added, *self.changed]

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.changed or self.removed)


@dataclass(slots=True)
class Manifest:
    embedder_id: str = ""
    head_commit: str = ""
    updated_at: str = ""
    files: dict[str, FileRecord] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return cls()  # corrupt manifest just means a full re-index

        if data.get("version") != MANIFEST_VERSION:
            return cls()

        return cls(
            embedder_id=data.get("embedder_id", ""),
            head_commit=data.get("head_commit", ""),
            updated_at=data.get("updated_at", ""),
            files={
                p: FileRecord(path=p, **rec) for p, rec in data.get("files", {}).items()
            },
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MANIFEST_VERSION,
            "embedder_id": self.embedder_id,
            "head_commit": self.head_commit,
            "updated_at": datetime.now(UTC).isoformat(),
            "files": {
                p: {"hash": r.hash, "size": r.size, "lang": r.lang, "n_chunks": r.n_chunks}
                for p, r in sorted(self.files.items())
            },
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path)  # atomic: a crash mid-write can't corrupt the manifest

    def diff(self, current: dict[str, str]) -> IndexDiff:
        """`current` maps repo-relative path -> content hash."""
        result = IndexDiff()
        for path, digest in current.items():
            known = self.files.get(path)
            if known is None:
                result.added.append(path)
            elif known.hash != digest:
                result.changed.append(path)
            else:
                result.unchanged.append(path)

        result.removed = [p for p in self.files if p not in current]
        return result

    def invalidated_by(self, embedder_id: str) -> bool:
        """A different embedder means different vectors — and possibly a different
        dimension, which would make the stored index silently unsearchable (R3)."""
        return bool(self.files) and self.embedder_id != embedder_id
