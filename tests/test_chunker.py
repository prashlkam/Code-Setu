"""Chunker tests.

The most important assertion here is `test_line_ranges_resolve`: it re-slices the
file using each chunk's claimed line range and checks the symbol is really there.
That invariant (BUILD_PLAN R1) is what every citation in the tool rests on, so it
runs against every language rather than a representative one.
"""

from __future__ import annotations

import pytest

from setu.chunk import chunk_file

SAMPLES: dict[str, str] = {
    "python": '''import os

CONST = 1


def backoff(attempt):
    """Compute the delay."""
    return 2 ** attempt


class Client:
    def charge(self, amount):
        return self._post(amount)

    def _post(self, amount):
        pass
''',
    "typescript": """import { x } from "y";

const RETRIES = 3;

/** Retries with exponential backoff. */
export async function retryWithBackoff<T>(fn: () => Promise<T>): Promise<T> {
  throw new Error("exhausted");
}

export class PaymentClient {
  async charge(amount: number): Promise<void> {}
}

export const helper = (a: number) => a * 2;
interface Config { url: string }
""",
    "go": """package payments

import "time"

// Backoff sleeps between attempts.
func Backoff(attempt int) time.Duration {
	return time.Second
}

type Client struct{ base string }

func (c Client) Charge(amount int) error {
	return nil
}
""",
    "rust": """use std::time::Duration;

/// Computes backoff.
pub fn backoff(attempt: u32) -> Duration {
    Duration::from_secs(1)
}

pub struct Client { base: String }

impl Client {
    pub fn charge(&self, amount: u32) -> Result<(), String> { Ok(()) }
}
""",
    "java": """package com.acme;

public class PaymentClient {
    /** Charges the card. */
    public void charge(int amount) {
        post(amount);
    }

    private void post(int a) {}
}
""",
}


@pytest.mark.parametrize("lang", sorted(SAMPLES))
def test_line_ranges_resolve(lang: str) -> None:
    """Every chunk's line range must actually contain the symbol it claims."""
    source = SAMPLES[lang]
    lines = source.splitlines()

    for chunk in chunk_file(source, f"sample.{lang}", lang):
        assert 1 <= chunk.start_line <= chunk.end_line <= len(lines), (
            f"{lang}: {chunk.location} out of bounds (file has {len(lines)} lines)"
        )
        if chunk.symbol and chunk.kind != "class_outline":
            sliced = "\n".join(lines[chunk.start_line - 1 : chunk.end_line])
            assert chunk.symbol in sliced, (
                f"{lang}: {chunk.location} claims symbol {chunk.symbol!r}, not found in range"
            )


@pytest.mark.parametrize("lang", sorted(SAMPLES))
def test_chunk_text_matches_source(lang: str) -> None:
    """Chunk text must be a verbatim slice of the file, never reconstructed."""
    source = SAMPLES[lang]
    for chunk in chunk_file(source, f"sample.{lang}", lang):
        if chunk.kind == "class_outline":
            continue  # synthesized summary, by design
        assert chunk.text in source, f"{lang}: {chunk.location} text is not a source slice"


def test_python_symbols_and_docstring() -> None:
    chunks = chunk_file(SAMPLES["python"], "sample.py", "python")
    by_symbol = {c.symbol_path: c for c in chunks}

    assert "backoff" in by_symbol
    assert "Compute the delay" in by_symbol["backoff"].doc
    # Methods are chunked individually and qualified by their class.
    assert "Client.charge" in by_symbol
    assert "Client._post" in by_symbol
    assert by_symbol["Client.charge"].kind == "method"


def test_class_is_not_emitted_whole() -> None:
    """A class contributes an outline plus per-method chunks, not one giant blob."""
    kinds = {c.kind for c in chunk_file(SAMPLES["python"], "sample.py", "python")}
    assert "class_outline" in kinds
    assert "class" not in kinds


def test_go_method_keeps_receiver() -> None:
    chunks = chunk_file(SAMPLES["go"], "sample.go", "go")
    paths = {c.symbol_path for c in chunks}
    assert "Client.Charge" in paths, "Go receiver must qualify the method name"


def test_short_named_declarations_survive_min_chars() -> None:
    """A one-line `type Client struct{}` is short but highly searchable."""
    chunks = chunk_file(SAMPLES["go"], "sample.go", "go", min_chars=200)
    assert any(c.symbol == "Client" and c.kind == "class" for c in chunks)


def test_oversized_function_splits_with_true_line_numbers() -> None:
    body = "\n".join(f"    x = {i}" for i in range(400))
    source = f"def huge():\n{body}\n"
    chunks = chunk_file(source, "huge.py", "python", max_chars=500)
    parts = [c for c in chunks if c.symbol == "huge"]

    assert len(parts) > 1, "oversized function should split"
    assert {c.n_parts for c in parts} == {len(parts)}
    assert parts[0].start_line == 1
    # Parts must cover the real file, not restart their numbering at 1.
    assert parts[-1].end_line == len(source.splitlines())
    for part in parts:
        assert part.symbol_path == "huge"


def test_unknown_language_falls_back_not_drops() -> None:
    source = "\n".join(f"line {i}" for i in range(50))
    chunks = chunk_file(source, "notes.xyz", "text")
    assert chunks
    assert all(c.kind == "block" for c in chunks)


def test_markdown_splits_on_headings() -> None:
    source = "# Title\n\nIntro text here.\n\n## Setup\n\nRun the thing.\n\n## Usage\n\nUse it.\n"
    chunks = chunk_file(source, "README.md", "markdown")
    titles = {c.symbol for c in chunks}
    assert {"Title", "Setup", "Usage"} <= titles
    assert all(c.kind == "prose" for c in chunks)


def test_chunk_id_is_content_addressed() -> None:
    a = chunk_file(SAMPLES["python"], "sample.py", "python")
    b = chunk_file(SAMPLES["python"], "sample.py", "python")
    assert [c.id for c in a] == [c.id for c in b], "identical input must yield identical ids"

    changed = chunk_file(SAMPLES["python"].replace("2 ** attempt", "3 ** attempt"), "sample.py", "python")
    ids_a = {c.symbol_path: c.id for c in a}
    ids_c = {c.symbol_path: c.id for c in changed}
    assert ids_a["backoff"] != ids_c["backoff"], "edited body must change the chunk id"
    assert ids_a["Client.charge"] == ids_c["Client.charge"], "untouched symbol must keep its id"
