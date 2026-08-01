"""Per-language tree-sitter node-type rules.

Node type names were read off real parse trees rather than assumed — they differ
more than you'd expect (TypeScript wraps declarations in `export_statement`, Rust
puts methods under `impl_item`, Go keeps them at top level as `method_declaration`).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class LangRule:
    #: Nodes that are a callable definition — emitted as their own chunk.
    functions: frozenset[str]
    #: Nodes that group members — we descend for members and emit an outline.
    containers: frozenset[str] = frozenset()
    #: Wrapper nodes to see through (`export function f() {}`, `@dec def f()`).
    unwrap: frozenset[str] = frozenset()
    #: Nodes that declare a type/interface with no member functions worth splitting.
    standalone: frozenset[str] = frozenset()
    #: Variable-declaration nodes that may hold a function value (JS/TS arrows).
    value_decls: frozenset[str] = frozenset()
    #: Comment node types, for picking up leading doc comments.
    comments: frozenset[str] = field(default=frozenset({"comment"}))


_JS_FUNCS = frozenset(
    {
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "function_signature",
    }
)
_JS_CONTAINERS = frozenset({"class_declaration", "class"})
_JS_STANDALONE = frozenset({"interface_declaration", "type_alias_declaration", "enum_declaration"})
_JS_UNWRAP = frozenset({"export_statement", "ambient_declaration"})
_JS_VALUE = frozenset({"lexical_declaration", "variable_declaration"})

_C_FAMILY_FUNCS = frozenset({"function_definition", "declaration"})

RULES: dict[str, LangRule] = {
    "python": LangRule(
        functions=frozenset({"function_definition"}),
        containers=frozenset({"class_definition"}),
        unwrap=frozenset({"decorated_definition"}),
    ),
    "javascript": LangRule(
        functions=_JS_FUNCS,
        containers=_JS_CONTAINERS,
        unwrap=_JS_UNWRAP,
        value_decls=_JS_VALUE,
    ),
    "typescript": LangRule(
        functions=_JS_FUNCS,
        containers=_JS_CONTAINERS,
        standalone=_JS_STANDALONE,
        unwrap=_JS_UNWRAP,
        value_decls=_JS_VALUE,
    ),
    "tsx": LangRule(
        functions=_JS_FUNCS,
        containers=_JS_CONTAINERS,
        standalone=_JS_STANDALONE,
        unwrap=_JS_UNWRAP,
        value_decls=_JS_VALUE,
    ),
    "go": LangRule(
        functions=frozenset({"function_declaration", "method_declaration"}),
        standalone=frozenset({"type_declaration"}),
    ),
    "rust": LangRule(
        functions=frozenset({"function_item"}),
        containers=frozenset({"impl_item", "trait_item"}),
        standalone=frozenset({"struct_item", "enum_item", "mod_item"}),
        comments=frozenset({"line_comment", "block_comment", "comment"}),
    ),
    "java": LangRule(
        functions=frozenset({"method_declaration", "constructor_declaration"}),
        containers=frozenset({"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}),
        comments=frozenset({"line_comment", "block_comment", "comment"}),
    ),
    "kotlin": LangRule(
        functions=frozenset({"function_declaration"}),
        containers=frozenset({"class_declaration", "object_declaration"}),
        comments=frozenset({"line_comment", "multiline_comment", "comment"}),
    ),
    "csharp": LangRule(
        functions=frozenset({"method_declaration", "constructor_declaration", "property_declaration"}),
        containers=frozenset({"class_declaration", "interface_declaration", "struct_declaration", "record_declaration"}),
        standalone=frozenset({"enum_declaration"}),
    ),
    "ruby": LangRule(
        functions=frozenset({"method", "singleton_method"}),
        containers=frozenset({"class", "module"}),
    ),
    "c": LangRule(
        functions=_C_FAMILY_FUNCS,
        standalone=frozenset({"struct_specifier", "enum_specifier", "type_definition"}),
    ),
    "cpp": LangRule(
        functions=_C_FAMILY_FUNCS,
        containers=frozenset({"class_specifier", "namespace_definition"}),
        standalone=frozenset({"struct_specifier", "enum_specifier", "type_definition"}),
    ),
    "php": LangRule(
        functions=frozenset({"function_definition", "method_declaration"}),
        containers=frozenset({"class_declaration", "interface_declaration", "trait_declaration"}),
    ),
    "bash": LangRule(functions=frozenset({"function_definition"})),
    "lua": LangRule(functions=frozenset({"function_declaration"})),
    "scala": LangRule(
        functions=frozenset({"function_definition"}),
        containers=frozenset({"class_definition", "object_definition", "trait_definition"}),
    ),
    "swift": LangRule(
        functions=frozenset({"function_declaration"}),
        containers=frozenset({"class_declaration", "protocol_declaration"}),
    ),
}

#: Languages we can parse but chunk as prose, not code.
PROSE = {"markdown"}


def rule_for(lang: str) -> LangRule | None:
    return RULES.get(lang)


def supported_languages() -> list[str]:
    return sorted(RULES)
