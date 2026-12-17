"""Typer CLI entry point for RAG data ingestion, benchmarking, querying, and inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from rag_ingestion.config import BenchmarkConfig, ChunkingConfig, EmbeddingConfig, IngestionConfig
from rag_ingestion.corpus_generator import generate_corpus_and_eval
from rag_ingestion.embeddings import create_embedder
from rag_ingestion.evaluation import run_benchmark
from rag_ingestion.pipeline import IngestionPipeline
from rag_ingestion.vectorstore import FAISSVectorStore

app = typer.Typer(
    name="rag-ingest",
    help="Multi-strategy RAG Data Ingestion Pipeline & Benchmark CLI.",
    no_args_is_help=True,
)
console = Console()


def _build_config(
    *,
    model: str = "BAAI/bge-small-en-v1.5",
    fixed_mode: Literal["char", "token"] = "char",
    fake_embeddings: bool = False,
    root: Path | None = None,
) -> IngestionConfig:
    kwargs: dict = {
        "chunking": ChunkingConfig(fixed_mode=fixed_mode),
        "embedding": EmbeddingConfig(model_name=model, use_fake=fake_embeddings),
    }
    if root is not None:
        kwargs["project_root"] = root
    return IngestionConfig(**kwargs)


@app.command("generate-corpus")
def generate_corpus_cmd(
    root: Annotated[
        Path | None,
        typer.Option(help="Optional repository root override."),
    ] = None,
) -> None:
    """Generate the reproducible multi-format sample corpus and 24-item eval dataset."""
    cfg = _build_config(root=root)
    paths = generate_corpus_and_eval(cfg)
    table = Table(title="Generated Corpus & Evaluation Artifacts")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", style="green")
    for name, path in paths.items():
        table.add_row(name, str(path))
    console.print(table)


@app.command("ingest")
def ingest_cmd(
    strategy: Annotated[
        str,
        typer.Option("--strategy", "-s", help="Strategy name or 'all' to build all 6 FAISS indexes."),
    ] = "all",
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="HuggingFace sentence-transformers embedding model."),
    ] = "BAAI/bge-small-en-v1.5",
    fixed_mode: Annotated[
        Literal["char", "token"],
        typer.Option("--fixed-mode", help="Unit for fixed_size chunker: 'char' or 'token'."),
    ] = "char",
    fake_embeddings: Annotated[
        bool,
        typer.Option(
            "--fake-embeddings",
            help="Use deterministic hash-based fake embedder (for fast offline smoke tests).",
        ),
    ] = False,
    root: Annotated[
        Path | None,
        typer.Option(help="Optional repository root override."),
    ] = None,
) -> None:
    """Load raw documents, chunk, deduplicate, embed, and persist FAISS indexes."""
    cfg = _build_config(
        model=model,
        fixed_mode=fixed_mode,
        fake_embeddings=fake_embeddings,
        root=root,
    )
    pipeline = IngestionPipeline(config=cfg)
    strategies = pipeline.available_strategies() if strategy == "all" else [strategy]

    for strat in strategies:
        if strat not in pipeline.available_strategies():
            valid = ", ".join(pipeline.available_strategies())
            raise typer.BadParameter(f"Unknown strategy '{strat}'. Valid: {valid}, all")

    results = pipeline.ingest_all(strategies=strategies, save=True)
    table = Table(title=f"Ingestion Summary (model={pipeline.embedder.model_name})")
    table.add_column("Strategy", style="cyan")
    table.add_column("Indexed Chunks", justify="right")
    table.add_column("Parents", justify="right")
    table.add_column("Dups Removed", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Index Size (KB)", justify="right")

    for strat, (store, elapsed, dups) in results.items():
        idx_dir = cfg.resolved_indexes_dir() / strat
        size_kb = FAISSVectorStore.directory_size_kb(idx_dir)
        table.add_row(
            strat,
            str(store.manifest.chunk_count),
            str(store.manifest.parent_count),
            str(dups),
            f"{elapsed:.3f}",
            f"{size_kb:.1f}",
        )
    console.print(table)


@app.command("benchmark")
def benchmark_cmd(
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="HuggingFace sentence-transformers embedding model."),
    ] = "BAAI/bge-small-en-v1.5",
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild/--no-rebuild", help="Rebuild strategy FAISS indexes before evaluating."),
    ] = True,
    fake_embeddings: Annotated[
        bool,
        typer.Option("--fake-embeddings", help="Use deterministic hash-based fake embedder."),
    ] = False,
    root: Annotated[
        Path | None,
        typer.Option(help="Optional repository root override."),
    ] = None,
) -> None:
    """Evaluate all 6 chunking strategies + recursive ablation and save reports & charts."""
    cfg = _build_config(model=model, fake_embeddings=fake_embeddings, root=root)
    summary = run_benchmark(
        ingestion_config=cfg,
        benchmark_config=BenchmarkConfig(),
        rebuild_indexes=rebuild,
        render_charts=True,
    )

    table = Table(title=f"Benchmark Results ({summary.eval_question_count} Golden Queries)")
    table.add_column("Strategy", style="cyan")
    table.add_column("Mode")
    table.add_column("Chunks", justify="right")
    table.add_column("Break %", justify="right")
    table.add_column("Hit@1", justify="right")
    table.add_column("Hit@3", justify="right")
    table.add_column("Hit@5", justify="right")
    table.add_column("Recall@5", justify="right")
    table.add_column("MRR", justify="right", style="bold green")
    table.add_column("NDCG@5", justify="right", style="bold yellow")
    table.add_column("Latency (ms)", justify="right")

    for m in summary.strategies:
        table.add_row(
            m.strategy,
            m.eval_mode,
            str(m.chunk_count),
            f"{m.mid_sentence_break_rate * 100:.1f}%",
            f"{m.hit_at_1:.3f}",
            f"{m.hit_at_3:.3f}",
            f"{m.hit_at_5:.3f}",
            f"{m.recall_at_5:.3f}",
            f"{m.mrr:.3f}",
            f"{m.ndcg_at_5:.3f}",
            f"{m.mean_query_latency_ms:.2f}",
        )
    console.print(table)
    console.print(
        f"[bold green]Best Strategy (MRR):[/bold green] {summary.best_strategy_by_mrr} | "
        f"[bold yellow]Best Strategy (NDCG@5):[/bold yellow] {summary.best_strategy_by_ndcg5}"
    )
    console.print(f"Reports saved to: {cfg.resolved_reports_dir()}")
    console.print(f"Charts saved to: {cfg.resolved_charts_dir()}")


@app.command("query")
def query_cmd(
    question: Annotated[str, typer.Argument(help="Natural language search query.")],
    strategy: Annotated[
        str,
        typer.Option("--strategy", "-s", help="Strategy index to search."),
    ] = "recursive",
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, max=20, help="Number of results to return."),
    ] = 3,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="Optional embedding model override (defaults to manifest model).",
        ),
    ] = None,
    resolve_parent: Annotated[
        bool,
        typer.Option(
            "--resolve-parent/--no-resolve-parent",
            help="Show resolved parent context block for hierarchical hits.",
        ),
    ] = True,
    fake_embeddings: Annotated[
        bool,
        typer.Option("--fake-embeddings", help="Use FakeEmbedder."),
    ] = False,
    root: Annotated[
        Path | None,
        typer.Option(help="Optional repository root override."),
    ] = None,
) -> None:
    """Query a persisted FAISS strategy index and inspect ranked chunks + metadata."""
    cfg = _build_config(fake_embeddings=fake_embeddings, root=root)
    index_dir = cfg.resolved_indexes_dir() / strategy
    store = FAISSVectorStore.load(index_dir)

    active_model = model or store.manifest.embedding_model
    use_fake = fake_embeddings or (active_model == "fake-hash-embedder")
    embedder = create_embedder(EmbeddingConfig(model_name=active_model, use_fake=use_fake))

    hits = store.search(question, embedder=embedder, top_k=top_k)
    if not hits:
        console.print("[yellow]No results found.[/yellow]")
        return

    console.print(
        f"[bold]Query:[/bold] {question}  |  [bold]Strategy:[/bold] {strategy}  |  "
        f"[bold]Model:[/bold] {store.manifest.embedding_model}"
    )
    for hit in hits:
        meta = hit.chunk.metadata
        header = (
            f"Rank #{hit.rank} | Score: {hit.score:.4f} | Source: {meta.source_file} "
            f"| Page: {meta.page_number or '-'} | Heading: {meta.heading_path or '-'} "
            f"| Tokens: {meta.token_count}"
        )
        body = hit.chunk.text
        if resolve_parent and hit.parent_chunk is not None:
            body += f"\n\n[Resolved Parent ({hit.parent_chunk.metadata.char_count} chars)]:\n{hit.parent_chunk.text}"
        elif meta.window_before or meta.window_after:
            body += (
                f"\n\n[Window Before]: {meta.window_before or '-'}"
                f"\n[Window After]: {meta.window_after or '-'}"
            )
        console.print(Panel(body, title=header, border_style="blue"))


@app.command("inspect")
def inspect_cmd(
    strategy: Annotated[
        str,
        typer.Option("--strategy", "-s", help="Strategy index to inspect."),
    ] = "structure_aware",
    limit: Annotated[
        int,
        typer.Option("--limit", "-n", min=1, max=50, help="Number of chunks to display."),
    ] = 5,
    source: Annotated[
        str | None,
        typer.Option("--source", help="Optional source_file filter."),
    ] = None,
    root: Annotated[
        Path | None,
        typer.Option(help="Optional repository root override."),
    ] = None,
) -> None:
    """Inspect persisted chunks and metadata fields for a given strategy."""
    cfg = _build_config(root=root)
    index_dir = cfg.resolved_indexes_dir() / strategy
    store = FAISSVectorStore.load(index_dir)

    chunks = store.chunks
    if source:
        chunks = [c for c in chunks if c.metadata.source_file == source]

    console.print(
        f"[bold]Strategy:[/bold] {store.manifest.strategy} | "
        f"[bold]Indexed Chunks:[/bold] {store.manifest.chunk_count} | "
        f"[bold]Parents:[/bold] {store.manifest.parent_count} | "
        f"[bold]Dups Removed:[/bold] {store.manifest.duplicates_removed}"
    )

    for chunk in chunks[:limit]:
        m = chunk.metadata
        title = (
            f"{m.source_file} | id={m.chunk_id[:8]} | chars={m.char_count} "
            f"| tokens={m.token_count} | page={m.page_number or '-'} "
            f"| heading={m.heading_path or '-'} | parent={m.parent_id[:8] if m.parent_id else '-'}"
        )
        console.print(Panel(chunk.text, title=title, border_style="cyan"))


if __name__ == "__main__":
    app()
