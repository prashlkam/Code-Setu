"""Chunkers for files we can't (or shouldn't) parse as code.

Used for unknown languages, markdown, and any file whose grammar fails to load —
Setu should degrade to worse retrieval, never to skipping the file silently.
"""

from __future__ import annotations

import re

from setu.models import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def line_window_chunks(
    text: str,
    path: str,
    lang: str,
    *,
    max_chars: int,
    overlap_chars: int,
    kind: str = "block",
) -> list[Chunk]:
    """Split on line boundaries, never mid-line, so citations stay honest."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    chunks: list[Chunk] = []
    start_idx = 0
    byte_offset = 0

    while start_idx < len(lines):
        size = 0
        end_idx = start_idx
        while end_idx < len(lines) and size + len(lines[end_idx]) <= max_chars:
            size += len(lines[end_idx])
            end_idx += 1
        if end_idx == start_idx:  # single line longer than max_chars
            end_idx = start_idx + 1
            size = len(lines[start_idx])

        body = "".join(lines[start_idx:end_idx])
        chunks.append(
            Chunk(
                path=path,
                lang=lang,
                kind=kind,  # type: ignore[arg-type]
                text=body,
                start_line=start_idx + 1,
                end_line=end_idx,
                start_byte=byte_offset,
                end_byte=byte_offset + len(body.encode()),
            )
        )

        if end_idx >= len(lines):
            break

        # Step back by roughly `overlap_chars` worth of lines so a symbol split
        # across a boundary still appears whole in one chunk.
        back = 0
        overlap_lines = 0
        while (
            overlap_lines < end_idx - start_idx - 1
            and back + len(lines[end_idx - 1 - overlap_lines]) <= overlap_chars
        ):
            back += len(lines[end_idx - 1 - overlap_lines])
            overlap_lines += 1

        next_start = end_idx - overlap_lines
        byte_offset += len("".join(lines[start_idx:next_start]).encode())
        start_idx = next_start

    return chunks


def markdown_chunks(text: str, path: str, *, max_chars: int, overlap_chars: int) -> list[Chunk]:
    """Split markdown at headings — a section is the natural semantic unit."""
    lines = text.splitlines(keepends=True)
    sections: list[tuple[int, str]] = []  # (start line index, heading title)

    for i, line in enumerate(lines):
        if m := _HEADING.match(line):
            sections.append((i, m.group(2).strip()))

    if not sections:
        return line_window_chunks(
            text, path, "markdown", max_chars=max_chars, overlap_chars=overlap_chars, kind="prose"
        )

    if sections[0][0] > 0:
        sections.insert(0, (0, ""))

    chunks: list[Chunk] = []
    for idx, (start_idx, title) in enumerate(sections):
        end_idx = sections[idx + 1][0] if idx + 1 < len(sections) else len(lines)
        body = "".join(lines[start_idx:end_idx])
        if not body.strip():
            continue

        byte_offset = len("".join(lines[:start_idx]).encode())
        if len(body) <= max_chars:
            chunks.append(
                Chunk(
                    path=path,
                    lang="markdown",
                    kind="prose",
                    text=body,
                    start_line=start_idx + 1,
                    end_line=end_idx,
                    start_byte=byte_offset,
                    end_byte=byte_offset + len(body.encode()),
                    symbol=title,
                    symbol_path=title,
                )
            )
        else:
            for part in line_window_chunks(
                body, path, "markdown", max_chars=max_chars, overlap_chars=overlap_chars, kind="prose"
            ):
                part.start_line += start_idx
                part.end_line += start_idx
                part.start_byte += byte_offset
                part.end_byte += byte_offset
                part.symbol = title
                part.symbol_path = title
                chunks.append(part)

    return chunks
