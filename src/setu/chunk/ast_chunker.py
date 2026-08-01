"""AST-aware chunking.

The rule the proposal asks for: chunk on function/class/module boundaries so
retrieved context is always semantically whole, and carry exact line ranges so
every answer can cite them.

Two subtleties worth naming:

* **Classes are not emitted whole.** A 900-line class would swamp retrieval and
  bury the one method that answers the question. Instead each method becomes its
  own chunk and the class contributes a lightweight *outline* chunk (declaration
  plus member signatures) so "what does this class do" still retrieves something.
* **Oversized functions are split, but never mid-line**, and each part keeps the
  true source line numbers — a citation into part 3 of a long function still
  points at the real lines on disk.
"""

from __future__ import annotations

from tree_sitter import Node

from setu.chunk import fallback
from setu.chunk.registry import PROSE, LangRule, rule_for
from setu.models import Chunk

_MAX_SIGNATURE_LINES = 3
_parser_cache: dict[str, object] = {}


def _get_parser(lang: str):
    if lang not in _parser_cache:
        from tree_sitter_language_pack import get_parser

        _parser_cache[lang] = get_parser(lang)  # type: ignore[arg-type]
    return _parser_cache[lang]


def chunk_file(
    text: str,
    path: str,
    lang: str,
    *,
    max_chars: int = 6000,
    overlap_chars: int = 400,
    min_chars: int = 40,
) -> list[Chunk]:
    """Chunk one file. Never raises — falls back to line windows on any failure."""
    if lang in PROSE:
        return fallback.markdown_chunks(
            text, path, max_chars=max_chars, overlap_chars=overlap_chars
        )

    rule = rule_for(lang)
    if rule is None:
        return fallback.line_window_chunks(
            text, path, lang, max_chars=max_chars, overlap_chars=overlap_chars
        )

    try:
        parser = _get_parser(lang)
        data = text.encode("utf-8")
        tree = parser.parse(data)  # type: ignore[attr-defined]
    except Exception:
        # Grammar unavailable (e.g. offline first use) — degrade, don't drop.
        return fallback.line_window_chunks(
            text, path, lang, max_chars=max_chars, overlap_chars=overlap_chars
        )

    chunks: list[Chunk] = []
    leftovers: list[Node] = []

    for node in tree.root_node.children:
        target = _unwrap(node, rule)

        if _is_function(target, rule):
            chunks.extend(_function_chunks(target, node, data, path, lang, rule, "", max_chars, overlap_chars))
        elif target.type in rule.containers:
            chunks.extend(_container_chunks(target, node, data, path, lang, rule, max_chars, overlap_chars))
        elif target.type in rule.standalone:
            chunks.extend(
                _emit(node, data, path, lang, "class", _name_of(target, data), _name_of(target, data),
                      _signature(target, data), _leading_doc(node, data, rule), max_chars, overlap_chars)
            )
        elif fn := _value_function(target, rule):
            name = _value_name(target, data)
            chunks.extend(
                _emit(node, data, path, lang, "function", name, name,
                      _signature(fn, data), _leading_doc(node, data, rule), max_chars, overlap_chars)
            )
        elif target.type in rule.comments:
            continue  # folded into the following declaration's doc
        else:
            leftovers.append(node)

    chunks.extend(_leftover_chunks(leftovers, data, path, lang, max_chars, overlap_chars))
    # `min_chars` exists to drop noise runs, not declarations. A one-line
    # `type Client struct{}` is short *and* exactly what someone searches for, so
    # anything carrying a symbol name is kept regardless of length.
    chunks = [c for c in chunks if c.symbol or len(c.text.strip()) >= min_chars]
    chunks.sort(key=lambda c: (c.start_line, c.part))
    return chunks


# --------------------------------------------------------------------------- #
# node helpers
# --------------------------------------------------------------------------- #


def _unwrap(node: Node, rule: LangRule) -> Node:
    """See through `export`/decorator wrappers to the declaration inside."""
    current = node
    for _ in range(4):  # bounded: `export default @dec class` and no deeper
        if current.type not in rule.unwrap:
            return current
        inner = next(
            (c for c in current.named_children if c.type not in rule.comments),
            None,
        )
        if inner is None:
            return current
        current = inner
    return current


def _is_function(node: Node, rule: LangRule) -> bool:
    if node.type not in rule.functions:
        return False
    # C's `declaration` covers both prototypes and variables; only take real bodies.
    if node.type == "declaration":
        return node.child_by_field_name("body") is not None
    return True


def _value_function(node: Node, rule: LangRule) -> Node | None:
    """`const foo = () => {}` — a function hiding inside a variable declaration."""
    if node.type not in rule.value_decls:
        return None
    for declarator in node.named_children:
        value = declarator.child_by_field_name("value")
        if value is not None and value.type in {"arrow_function", "function", "function_expression"}:
            return value
    return None


def _value_name(node: Node, data: bytes) -> str:
    for declarator in node.named_children:
        name = declarator.child_by_field_name("name")
        if name is not None:
            return _text(name, data)
    return ""


def _text(node: Node, data: bytes) -> str:
    return data[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _receiver_type(node: Node, data: bytes) -> str:
    """Type name from a Go-style receiver: `func (c *Client) Charge()` -> Client."""
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return ""
    text = _text(receiver, data).strip().strip("()")
    # `c *Client` / `c Client` / `*Client` -> Client
    return text.split()[-1].lstrip("*").split("[")[0] if text else ""


def _name_of(node: Node, data: bytes, _depth: int = 0) -> str:
    for field in ("name", "type", "declarator", "pattern"):
        child = node.child_by_field_name(field)
        if child is not None:
            name = _text(child, data).strip()
            # C declarators carry the parameter list; keep just the identifier.
            if "(" in name:
                name = name.split("(")[0].strip().lstrip("*")
            if name:
                return name

    # Some declarations hold the name one level down — Go's `type_declaration`
    # wraps a `type_spec`, C's `declaration` wraps a declarator.
    if _depth == 0:
        for child in node.named_children:
            if name := _name_of(child, data, _depth + 1):
                return name
    return ""


def _body_of(node: Node) -> Node | None:
    body = node.child_by_field_name("body")
    if body is not None:
        return body
    return next(
        (
            c
            for c in node.named_children
            if c.type.endswith(("_body", "block", "declaration_list", "field_declaration_list"))
        ),
        None,
    )


def _signature(node: Node, data: bytes) -> str:
    """Declaration text up to the body — capped so a long parameter list can't
    turn the signature into the whole function."""
    body = _body_of(node)
    end = body.start_byte if body is not None else node.end_byte
    sig = data[node.start_byte : end].decode("utf-8", errors="replace").strip()
    lines = sig.splitlines()
    if len(lines) > _MAX_SIGNATURE_LINES:
        sig = "\n".join(lines[:_MAX_SIGNATURE_LINES]) + " …"
    return sig.rstrip("{( \t\n")


def _leading_doc(node: Node, data: bytes, rule: LangRule) -> str:
    """Comment block immediately above a declaration (no blank line between)."""
    parts: list[str] = []
    sibling = node.prev_sibling
    end_row = node.start_point[0]

    while sibling is not None and sibling.type in rule.comments:
        if end_row - sibling.end_point[0] > 1:
            break
        parts.append(_text(sibling, data))
        end_row = sibling.start_point[0]
        sibling = sibling.prev_sibling

    return "\n".join(reversed(parts)).strip()


def _docstring(node: Node, data: bytes) -> str:
    """Python-style docstring: first statement of the body is a bare string."""
    body = _body_of(node)
    if body is None:
        return ""
    first = next(iter(body.named_children), None)
    if first is None:
        return ""
    if first.type == "expression_statement":
        first = next(iter(first.named_children), None)
    if first is not None and first.type == "string":
        return _text(first, data).strip()
    return ""


# --------------------------------------------------------------------------- #
# chunk builders
# --------------------------------------------------------------------------- #


def _emit(
    node: Node,
    data: bytes,
    path: str,
    lang: str,
    kind: str,
    symbol: str,
    symbol_path: str,
    signature: str,
    doc: str,
    max_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    """Build one chunk, splitting it if oversized (R2)."""
    text = _text(node, data)
    start_line = node.start_point[0] + 1
    end_line = node.end_point[0] + 1

    base = Chunk(
        path=path,
        lang=lang,
        kind=kind,  # type: ignore[arg-type]
        text=text,
        start_line=start_line,
        end_line=end_line,
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        symbol=symbol,
        symbol_path=symbol_path or symbol,
        signature=signature,
        doc=doc,
    )

    if len(text) <= max_chars:
        return [base]

    parts = fallback.line_window_chunks(
        text, path, lang, max_chars=max_chars, overlap_chars=overlap_chars, kind=kind
    )
    for i, part in enumerate(parts, start=1):
        # Rebase onto true file coordinates so citations stay accurate.
        part.start_line += start_line - 1
        part.end_line += start_line - 1
        part.start_byte += node.start_byte
        part.end_byte += node.start_byte
        part.symbol = symbol
        part.symbol_path = symbol_path or symbol
        part.signature = signature
        part.doc = doc if i == 1 else ""
        part.part = i
        part.n_parts = len(parts)
    return parts


def _function_chunks(
    target: Node,
    outer: Node,
    data: bytes,
    path: str,
    lang: str,
    rule: LangRule,
    parent: str,
    max_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    name = _name_of(target, data)
    # Go (and C++ out-of-line definitions) attach methods to a type via a
    # receiver rather than nesting them, so `Charge` alone would lose the fact
    # that it belongs to `Client`.
    parent = parent or _receiver_type(target, data)
    symbol_path = f"{parent}.{name}" if parent and name else name
    doc = _docstring(target, data) or _leading_doc(outer, data, rule)
    kind = "method" if parent else "function"
    return _emit(
        outer, data, path, lang, kind, name, symbol_path,
        _signature(target, data), doc, max_chars, overlap_chars,
    )


def _container_chunks(
    target: Node,
    outer: Node,
    data: bytes,
    path: str,
    lang: str,
    rule: LangRule,
    max_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    """Members as individual chunks, plus one outline chunk for the container."""
    name = _name_of(target, data)
    body = _body_of(target)
    chunks: list[Chunk] = []
    member_signatures: list[str] = []

    if body is not None:
        for child in body.named_children:
            member = _unwrap(child, rule)
            if _is_function(member, rule):
                chunks.extend(
                    _function_chunks(
                        member, child, data, path, lang, rule, name, max_chars, overlap_chars
                    )
                )
                member_signatures.append(_signature(member, data))

    if not chunks:
        # No member functions — the container is small enough to keep whole.
        return _emit(
            outer, data, path, lang, "class", name, name,
            _signature(target, data), _docstring(target, data) or _leading_doc(outer, data, rule),
            max_chars, overlap_chars,
        )

    outline_body = "\n".join([_signature(target, data), *(f"    {s}" for s in member_signatures)])
    doc = _docstring(target, data) or _leading_doc(outer, data, rule)
    chunks.append(
        Chunk(
            path=path,
            lang=lang,
            kind="class_outline",
            text=outline_body,
            start_line=outer.start_point[0] + 1,
            end_line=outer.end_point[0] + 1,
            start_byte=outer.start_byte,
            end_byte=outer.end_byte,
            symbol=name,
            symbol_path=name,
            signature=_signature(target, data),
            doc=doc,
        )
    )
    return chunks


def _leftover_chunks(
    nodes: list[Node],
    data: bytes,
    path: str,
    lang: str,
    max_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    """Top-level code that isn't a declaration — imports, constants, side effects.

    Grouped into runs of adjacent nodes so a file's imports form one chunk rather
    than twenty single-line ones.
    """
    if not nodes:
        return []

    runs: list[list[Node]] = [[nodes[0]]]
    for node in nodes[1:]:
        # <= 2 tolerates a single blank line, which is how most languages space
        # out their package/import/constant preamble.
        if node.start_point[0] - runs[-1][-1].end_point[0] <= 2:
            runs[-1].append(node)
        else:
            runs.append([node])

    chunks: list[Chunk] = []
    for i, run in enumerate(runs):
        start_byte, end_byte = run[0].start_byte, run[-1].end_byte
        text = data[start_byte:end_byte].decode("utf-8", errors="replace")
        if not text.strip():
            continue

        kind = "module_preamble" if i == 0 else "block"
        start_line = run[0].start_point[0] + 1
        if len(text) <= max_chars:
            chunks.append(
                Chunk(
                    path=path, lang=lang, kind=kind, text=text,  # type: ignore[arg-type]
                    start_line=start_line, end_line=run[-1].end_point[0] + 1,
                    start_byte=start_byte, end_byte=end_byte,
                )
            )
        else:
            for part in fallback.line_window_chunks(
                text, path, lang, max_chars=max_chars, overlap_chars=overlap_chars, kind=kind
            ):
                part.start_line += start_line - 1
                part.end_line += start_line - 1
                part.start_byte += start_byte
                part.end_byte += start_byte
                chunks.append(part)

    return chunks
