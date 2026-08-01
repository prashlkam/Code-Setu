"""Setu CLI.

Phase 1 surface: `index`, `search`, `status`. `ask` and `document` land in M3/M4.
"""

from __future__ import annotations

import json as jsonlib
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

from setu import __version__
from setu.config import SetuConfig, find_repo_root
from setu.index.indexer import Index

app = typer.Typer(
    name="setu",
    help="Ask your codebase questions, cited to exact file:line.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _load(path: str, embedder: str | None) -> Index:
    cfg = SetuConfig.load(find_repo_root(path))
    if embedder:
        cfg.embedder = embedder
    return Index(cfg)


@app.command()
def index(
    path: Annotated[str, typer.Argument(help="Repository path.")] = ".",
    full: Annotated[bool, typer.Option("--full", help="Discard the existing index and rebuild.")] = False,
    embedder: Annotated[str | None, typer.Option(help="local | voyage | hash")] = None,
) -> None:
    """Index a repository (incremental by default)."""
    idx = _load(path, embedder)
    console.print(f"[dim]root[/dim] {idx.cfg.root}  [dim]embedder[/dim] {idx.embedder.name}")

    with console.status("Indexing…") as status:

        def progress(file: str, i: int, total: int) -> None:
            status.update(f"[{i}/{total}] {file}")

        stats = idx.build(full=full, progress=progress)

    if stats.unchanged:
        console.print("[green]Index already up to date.[/green]")
    else:
        console.print(
            f"[green]Indexed[/green] {stats.files_indexed} file(s), "
            f"{stats.chunks_written} chunk(s) written"
            + (f", {stats.chunks_deleted} removed" if stats.chunks_deleted else "")
        )
    console.print(
        f"[dim]{stats.files_skipped_unchanged} unchanged, "
        f"{stats.files_scanned} scanned, {idx.store.count()} chunks total[/dim]"
    )

    for err in stats.errors[:10]:
        console.print(f"[yellow]warn[/yellow] {err}")
    if len(stats.errors) > 10:
        console.print(f"[yellow]…and {len(stats.errors) - 10} more warnings[/yellow]")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="What to look for.")],
    path: Annotated[str, typer.Option("--path", "-p", help="Repository path.")] = ".",
    k: Annotated[int, typer.Option("-k", help="Number of results.")] = 8,
    lang: Annotated[str | None, typer.Option(help="Filter by language.")] = None,
    show_code: Annotated[bool, typer.Option("--code", help="Print the matching source.")] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Retrieve the chunks most relevant to a query."""
    idx = _load(path, None)
    where = f"lang = '{lang}'" if lang else None
    hits = idx.search(query, k=k, where=where)

    if json_out:
        print(
            jsonlib.dumps(
                [
                    {
                        "location": h.chunk.location,
                        "score": round(h.score, 4),
                        "symbol_path": h.chunk.symbol_path,
                        "kind": h.chunk.kind,
                        "lang": h.chunk.lang,
                    }
                    for h in hits
                ],
                indent=2,
            )
        )
        return

    if not hits:
        console.print("[yellow]No results. Has this repo been indexed?[/yellow]")
        raise typer.Exit(1)

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("score", justify="right", style="cyan", width=6)
    table.add_column("location", style="green")
    table.add_column("symbol")
    table.add_column("kind", style="dim")

    for hit in hits:
        table.add_row(
            f"{hit.score:.3f}", hit.chunk.location, hit.chunk.symbol_path or "—", hit.chunk.kind
        )
    console.print(table)

    if show_code:
        for hit in hits:
            console.print(f"\n[green]{hit.chunk.location}[/green] [dim]{hit.chunk.symbol_path}[/dim]")
            console.print(
                Syntax(
                    hit.chunk.text,
                    hit.chunk.lang if hit.chunk.lang != "text" else "text",
                    line_numbers=True,
                    start_line=hit.chunk.start_line,
                    theme="ansi_dark",
                )
            )


@app.command()
def status(
    path: Annotated[str, typer.Argument(help="Repository path.")] = ".",
) -> None:
    """Show what is currently indexed."""
    idx = _load(path, None)
    for key, value in idx.status().items():
        console.print(f"[dim]{key:12}[/dim] {value}")


@app.command()
def version() -> None:
    """Print the Setu version."""
    console.print(__version__)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
