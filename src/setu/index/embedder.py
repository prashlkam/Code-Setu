"""Embedding backends.

`local` is the default on purpose (BUILD_PLAN D3): the proposal names client-code
confidentiality as the decision to get right early, so the path where code never
leaves the machine is the default path and the cloud path is the deliberate opt-in.

`hash` is a deterministic, dependency-free embedder used by the test suite so CI
never needs network access or a model download. It is not useful for retrieval
quality — only for exercising the pipeline.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    name: str
    model: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of unit-norm vectors."""
        ...


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Unit-norm rows, so cosine similarity is just a dot product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


class HashEmbedder:
    """Deterministic bag-of-tokens hashing. For tests only."""

    name = "hash"

    def __init__(self, dim: int = 256, model: str = "hash-v1") -> None:
        self.dim = dim
        self.model = model

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                out[i, int.from_bytes(digest, "big") % self.dim] += 1.0
        return _normalize(out)


class LocalEmbedder:
    """ONNX embeddings via fastembed — no API key, no data leaving the machine."""

    name = "local"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Local embeddings need the 'local' extra: pip install 'setu-code[local]'"
            ) from exc

        self.model = model
        self._backend = TextEmbedding(model_name=model)
        self.dim = len(next(iter(self._backend.embed(["probe"]))))

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.array(list(self._backend.embed(texts)), dtype=np.float32)
        return _normalize(vectors)


class VoyageEmbedder:
    """Voyage AI — best-in-class on code, but sends snippets off the machine.

    Only reach for this where the code is not confidential, or where a
    data-handling agreement is already in place (proposal section 6).
    """

    name = "voyage"

    def __init__(self, model: str = "voyage-code-3") -> None:
        try:
            import voyageai
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Voyage embeddings need the 'voyage' extra: pip install 'setu-code[voyage]'"
            ) from exc

        self.model = model
        self._client = voyageai.Client()
        self.dim = 1024

    def encode(self, texts: list[str]) -> np.ndarray:
        result = self._client.embed(texts, model=self.model, input_type="document")
        return _normalize(np.array(result.embeddings, dtype=np.float32))


def build_embedder(name: str, model: str | None = None) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "local":
        return LocalEmbedder(model or "BAAI/bge-small-en-v1.5")
    if name == "voyage":
        return VoyageEmbedder(model or "voyage-code-3")
    raise ValueError(f"unknown embedder {name!r} (expected: local, voyage, hash)")


def embedder_id(embedder: Embedder) -> str:
    """Identity recorded in the manifest. A change here invalidates the index (R3)."""
    return f"{embedder.name}:{embedder.model}:{embedder.dim}"
