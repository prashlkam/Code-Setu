# Setu — Build Plan

**Working name:** Setu (सेतु, "bridge")
**Source:** `codebase-qna-rag-n-docs-tool-proposal.md`
**Status:** M0–M1 in progress · Plan revision 1 · 2026-08-01

This document turns the proposal into an executable engineering plan. The proposal
answers *why* and *what*; this answers *in what order, with what interfaces, and how
we know each step is done*.

---

## 1. What we are building

A CLI that indexes a git repository into an AST-aware vector index, answers natural
language questions about it with `file:line` citations, refuses when retrieval is
weak, and drafts comments/docs as reviewable diffs — never auto-applied.

**Phase 1 exit condition (the thing that must exist in 2–3 weeks):**

```bash
setu index .
setu ask "how does retry logic work in the payment service?"
setu document src/payments/retry.py --symbol backoff > docs.patch
git apply docs.patch   # developer's choice, always
```

---

## 2. Locked decisions

These are settled; changing one is a plan revision, not a judgement call mid-build.

| # | Decision | Rationale |
|---|---|---|
| D1 | **Python 3.11+**, packaged for PyPI, `uv` for dev | Strongest RAG ecosystem; tree-sitter, LanceDB, BM25, `anthropic` all first-class. Verified installing clean on 3.14. |
| D2 | **LanceDB** as the vector store, not Chroma | Embedded, zero-daemon, file-backed under `.setu/` — no server to run for a personal CLI. Columnar predicate pushdown gives us metadata filtering (by path/lang/kind) for free. Migration path to pgvector for Phase 3 stays open behind the `VectorStore` protocol. |
| D3 | **Local ONNX embeddings by default** (`fastembed`), Voyage AI opt-in | The proposal names client-code confidentiality as *the* decision to get right early. Defaulting to local means the confidential path is the default path, and the cloud path is the deliberate opt-in — not the reverse. Also makes the tool work offline and with no API key. |
| D4 | **`Embedder` is a protocol** with ≥3 impls: `local`, `voyage`, `hash` | `hash` is a deterministic, dependency-free embedder used by the test suite so CI never needs network or a model download. |
| D5 | **Index lives at `.setu/` in the repo root**, gitignored | Discoverable, per-repo, no global state to corrupt. Mirrors `.git/` mental model. |
| D6 | **Chunk identity is content-addressed** | `id = sha256(path + symbol_path + content_hash)[:16]`. Re-indexing an unchanged function is a no-op; this is what makes incremental re-index (M6) cheap rather than a rewrite. |
| D7 | **Doc generation only ever emits a unified diff to stdout/file** | Proposal §3 makes this a day-one design principle. Enforced structurally: the doc-gen module has no write path to source files at all, so "accidentally auto-applying" is not a bug that can be written. |
| D8 | **Every answer carries citations or is a refusal** | No third state. The answer schema requires ≥1 citation on any non-refusal, validated in code, not just prompted for. |
| D9 | Grammars via **`tree-sitter-language-pack`** | 100+ languages, prebuilt wheels, no compiler on the user's machine. Caveat below (R6). |
| D10 | **Prune excluded directories during traversal**, never filter afterwards | Found the hard way on the first real repo: Sarvam-CLI has 156k files, 144k of them in `node_modules`. Enumerate-then-filter took minutes; prune-while-walking takes 0.59s. This is the monorepo risk arriving in practice, not in theory. |
| D11 | **Text-encoded assets are excluded** (`.svg`, `.snap`, fonts) | They pass the binary check and then dominate chunk counts — 1,251 SVGs in Sarvam-CLI alone — while answering no question anyone asks. `.mdx` maps to markdown, because docs *are* worth retrieving. |

### Deferred (explicitly not now)

- Cross-repo reasoning (proposal non-goal).
- Any write path into source files.
- Slack/Teams, VS Code extension — Phase 3, needs sponsorship.
- Self-hosted answer model. The `AnswerEngine` protocol leaves room; no impl in Phase 1.

---

## 3. Module map

```
src/setu/
  cli.py               # typer app: index, search, ask, document, status, eval
  config.py            # SetuConfig — .setu/config.toml + env overrides
  models.py            # Chunk, FileRecord, SearchHit, Answer, Citation
  repo/
    walk.py            # gitignore-aware discovery, binary/size/vendor filters
    gitmeta.py         # HEAD sha, per-file last-modified commit
  chunk/
    registry.py        # language -> node types, symbol extraction rules
    ast_chunker.py     # tree-sitter chunking + oversize splitting
    fallback.py        # line-window + markdown-heading chunkers
  index/
    embedder.py        # Embedder protocol: local | voyage | hash
    store.py           # VectorStore protocol + LanceDBStore
    manifest.py        # file-hash manifest, drives incremental re-index
    indexer.py         # orchestration: walk -> chunk -> embed -> upsert
  retrieve/
    dense.py           # vector search
    keyword.py         # BM25 + exact symbol lookup
    hybrid.py          # RRF fusion + rerank + confidence scoring
  answer/
    engine.py          # Claude call, citation validation, refusal gate
    prompts.py
  docgen/
    style.py           # samples existing docstrings from the repo
    generate.py        # produces DocSuggestion objects
    patch.py           # DocSuggestion -> unified diff (only output path)
  eval/
    harness.py         # golden-set runner, citation-precision scoring
```

**Dependency rule:** arrows point down only — `cli → answer/docgen → retrieve → index → chunk → repo`. Nothing in `chunk/` or `index/` may import from `answer/`. This is what lets the doc generator reuse the Q&A index with no second pipeline (proposal §5).

---

## 4. Data contracts

Pinning these now because every later milestone reads them.

### 4.1 Chunk (LanceDB table `chunks`)

| Field | Type | Notes |
|---|---|---|
| `id` | str | content-addressed, see D6 |
| `vector` | fixed_size_list\<float32, D\> | D from embedder |
| `path` | str | repo-relative, POSIX separators |
| `lang` | str | tree-sitter language name, or `text` |
| `kind` | str | `function` \| `method` \| `class` \| `class_outline` \| `module_preamble` \| `block` \| `prose` |
| `symbol` | str | bare name, `""` for non-symbol chunks |
| `symbol_path` | str | `ClassName.method_name` — the citation-friendly identifier |
| `signature` | str | first line(s) of the declaration |
| `doc` | str | attached docstring / leading comment, if any |
| `start_line`, `end_line` | int32 | **1-based, inclusive** — this is the citation contract |
| `start_byte`, `end_byte` | int32 | for exact slicing on re-read |
| `text` | str | the code body |
| `embed_text` | str | what was actually embedded (see 4.2) |
| `content_hash` | str | sha256 of `text` |
| `file_hash` | str | sha256 of whole file — incremental invalidation key |
| `commit` | str | git HEAD at index time |
| `part` / `n_parts` | int32 | >1 only when an oversized symbol was split |

`start_line`/`end_line` being 1-based inclusive is load-bearing: it is what the CLI
prints, what the answer engine cites, and what the eval harness scores against.
Off-by-one here is a silent correctness bug in the tool's headline feature.

### 4.2 Embedding text template

Embedding raw code alone loses the path/symbol signal that engineers actually
search by. Every chunk embeds a header:

```
{path} · {lang}
{symbol_path} ({kind})
{signature}
{doc}
---
{text}
```

### 4.3 Manifest (`.setu/manifest.json`)

```json
{
  "version": 1,
  "embedder": {"name": "local", "model": "BAAI/bge-small-en-v1.5", "dim": 384},
  "head_commit": "abc123",
  "updated_at": "2026-08-01T10:00:00Z",
  "files": {"src/a.py": {"hash": "...", "size": 812, "n_chunks": 4, "lang": "python"}}
}
```

Re-index diffs the manifest against a fresh walk: **added** → chunk+embed,
**changed** → delete-by-path then re-add, **removed** → delete-by-path,
**unchanged** → skipped entirely. Changing the embedder invalidates everything
(dimension mismatch), and the manifest is what detects that.

---

## 5. Milestones

Each milestone has a binary acceptance test. "Done" means the test passes, not that
the code is written.

### Phase 1 — Personal MVP (proposal: 2–3 weeks)

| ID | Milestone | Est. | Acceptance criteria |
|---|---|---|---|
| **M0** | Scaffold | 0.5d | `uv run setu --help` works; pytest green; package builds an installable wheel. |
| **M1** | **Index core** — walker, AST chunker, embedder, LanceDB store | 2–3d | `setu index .` on a real ~500-file repo completes without error; `setu search "..."` returns ranked hits with correct `path:start-end`; every returned line range, when sliced from disk, contains the symbol it claims. Re-running `index` is a no-op (0 re-embeds). |
| **M2** | Hybrid retrieval | 1.5d | Exact symbol query (`retryWithBackoff`) ranks the defining chunk #1 — the case pure-dense retrieval misses. RRF fusion + rerank behind one `retrieve()` call returning a calibrated `confidence`. |
| **M3** | Answer engine + citations + refusal | 2d | Every non-refusal answer carries ≥1 citation, each validated to resolve to a real file and line range in the index (invalid citation = hard error, not a warning). Question with no supporting code returns an explicit refusal. |
| **M3.5** | **Eval harness** | 1d | 25-question golden set over a known repo; `setu eval run` reports citation precision and refusal correctness. Gates every later prompt change. |
| **M4** | Doc generation (single file/symbol) | 2–3d | `setu document <file> --symbol <name>` emits a unified diff that `git apply --check` accepts cleanly. Style sampled from the same repo. No code path writes to source. |
| **M5** | OSS release | 1d | Published to PyPI; README with a real recorded demo; `pipx install setu && setu index .` works from a clean machine. |

**Phase 1 total: ~11–13 working days**, consistent with the proposal's 2–3 week
evenings/weekends estimate.

### Phase 2 — Team-ready (proposal: +4–6 weeks)

| ID | Milestone | Acceptance criteria |
|---|---|---|
| **M6** | Incremental git-hook indexing | `setu install-hook` adds a post-commit hook; committing a 1-line change re-embeds only that file's chunks. Measured: <2s on a 500-file repo. |
| **M7** | Multi-language + confidence calibration | 8+ languages with per-language chunker tests. Refusal threshold tuned against the M3.5 golden set, not by feel. |
| **M8** | Module-level docs + README sections | `setu document --module src/payments/` synthesizes across files; still diff-only. |
| **M9** | Claude Code / editor integration | Answers and doc suggestions surface in-editor. |
| **M10** | Internal LTM pilot on a low-sensitivity repo | Baseline + post metrics captured per §7. |

### Phase 3 — CoE pilot (needs sponsorship)

Slack/Teams bot · CI "doc coverage" check with one-click generation ·
data-governance-approved architecture (self-hosted embeddings + private store) ·
formal pilot with a delivery team. **Gate: do not start before M10 has real numbers.**

---

## 6. Testing strategy

Three layers, because the failure modes are different:

1. **Unit** — chunker boundaries per language (the highest-value tests; a chunker
   off-by-one corrupts every downstream citation), manifest diffing, patch generation.
   Uses the `hash` embedder: no network, no model download, deterministic.
2. **Integration** — index a small fixture repo end to end, assert search hits and
   incremental re-index behaviour.
3. **Eval (M3.5)** — a golden Q&A set scored on *citation precision*, which is the
   proposal's own trust metric (§9). This is the regression net for prompt changes,
   where unit tests are useless.

---

## 7. Success metrics — how each is actually measured

The proposal lists six metrics; four need instrumentation built *into* the tool or
they will not exist when the pilot asks for them.

| Metric | Instrumentation | Built in |
|---|---|---|
| Citation precision | `setu eval run` golden set + senior-engineer spot-check | M3.5 |
| Diff acceptance rate | Log `document` invocations + whether the patch was applied (opt-in local telemetry, off by default) | M4 |
| Documentation coverage | `setu coverage` — % public symbols with docstrings, from the AST index we already have | M8 |
| Adoption (queries/week, retention) | Local usage log, opt-in aggregate for pilot only | M10 |
| Time-to-first-productive-commit | Manual, from git history of pilot team | M10 |
| Escalation rate | Survey of pilot team | M10 |

Telemetry is **opt-in and local-first**. A tool that phones home is a tool that
fails governance review for client engagements — the exact audience in Phase 3.

---

## 8. Risk register (engineering-level)

The proposal's risks §11 are the strategic ones; these are the ones that will
actually bite during the build.

| ID | Risk | Mitigation | Milestone |
|---|---|---|---|
| R1 | Chunker off-by-one corrupts every citation | Line ranges asserted by re-slicing from disk in tests; 1-based inclusive pinned in §4.1 | M1 |
| R2 | Oversized functions blow the context window | Split into overlapping parts with `part`/`n_parts`, citation still points at true source lines | M1 |
| R3 | Embedder swap silently produces garbage results (dim mismatch) | Manifest records embedder + dim; mismatch forces full re-index with a clear error | M1 |
| R4 | Dense retrieval misses exact symbol names | Hybrid BM25 + symbol index — this is *why* M2 exists, not an optimization | M2 |
| R5 | Model confidently answers from stale/partial context | Confidence gate calibrated against golden set, refusal is a first-class output | M3 |
| R6 | **`tree-sitter-language-pack` downloads grammars lazily on first use** — breaks in air-gapped client environments | Verified during planning. Pre-warm grammars at install, document the offline install path, pin the cache dir. Must be solved before any client-facing pilot. | M7 |
| R7 | Generated docs are plausible but wrong | Same grounded-retrieval discipline as Q&A + mandatory diff review (D7). Never auto-apply. | M4 |
| R8 | LanceDB API churn (pre-1.0, currently 0.36) | Isolated behind `VectorStore` protocol; version pinned with a compatibility test | M1 |

---

## 9. Open questions

1. **Package name.** `setu` on PyPI may be taken — check before M5. Fallbacks:
   `setu-code`, `askrepo`.
2. **Voyage vs. local embedding quality on code.** Worth a head-to-head on the M3.5
   golden set once it exists; decides the recommended default for the OSS README.
3. **Data governance owner at LTM** — proposal §6 flags this. Needs an answer before
   M10 touches any client repo, and it is a people-dependency with lead time. Start
   the conversation during Phase 1, not at the Phase 2 boundary.

---

## 10. Immediate next steps

1. M0 scaffold. ✅ in progress
2. M1 index core, dogfooded on a real repo.
3. M3.5 golden set built *against a repo you know well* — its quality caps the
   usefulness of every metric that follows it.
