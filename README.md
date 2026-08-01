# Code-Setu

**सेतु — "bridge".** A bridge between a codebase and the people who need to understand it.

Ask a repository questions in natural language and get answers grounded in the
actual source, cited to exact `file:line`. Then close the loop: have the same tool
draft the comments and docs for the code it just explained.

> **Status: early.** Milestone 1 (AST-aware indexing + retrieval) works.
> Q&A with citations (M3) and doc generation (M4) are next.
> See [BUILD_PLAN.md](BUILD_PLAN.md) for the full roadmap.

## What works today

```bash
setu index .                          # AST-aware index, incremental after the first run
setu search "retry with backoff"      # ranked chunks with file:line
setu search "charge" --code           # ...with the source inline
setu status                           # what's indexed
```

## Install

```bash
pip install -e ".[local]"
```

The `local` extra pulls in ONNX embeddings that run on your machine. That is the
default on purpose: code never leaves the host unless you explicitly opt into a
cloud embedder with `--embedder voyage`.

## Design commitments

These are constraints, not aspirations — each is enforced in code:

- **Citations are exact.** Line ranges are 1-based inclusive and verified against
  the file on disk by the test suite. A chunk that claims to contain a symbol must
  actually contain it.
- **Chunks are semantically whole.** tree-sitter splits on function/class
  boundaries, never at an arbitrary line count. Large classes contribute an
  outline plus one chunk per method, so retrieval returns the method you asked
  about rather than a 900-line blob.
- **Nothing is written to your source.** Doc generation (M4) emits a unified diff.
  There is no code path from the generator to your files.
- **Refusal over invention.** When retrieval is weak the tool will say so rather
  than guess (M3).

## Supported languages

Python, TypeScript/TSX, JavaScript, Go, Rust, Java, Kotlin, C#, Ruby, C, C++,
PHP, Swift, Scala, Bash, Lua — plus markdown as prose. Anything else is indexed
with line-window chunking rather than skipped.

## License
GPL Ver 3.0
