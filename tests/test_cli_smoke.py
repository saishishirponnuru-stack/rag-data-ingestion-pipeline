"""End-to-end Typer CLI smoke tests using FakeEmbedder in an isolated temp workspace."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from rag_ingestion.cli import app

runner = CliRunner()


def test_cli_end_to_end_smoke(tmp_path: Path) -> None:
    root_args = ["--root", str(tmp_path)]

    res_gen = runner.invoke(app, ["generate-corpus", *root_args])
    assert res_gen.exit_code == 0, res_gen.output
    assert (tmp_path / "data" / "raw" / "handbook_rag_architecture.pdf").exists()
    assert (tmp_path / "data" / "eval" / "eval_dataset.json").exists()

    res_ing = runner.invoke(app, ["ingest", "--strategy", "all", "--fake-embeddings", *root_args])
    assert res_ing.exit_code == 0, res_ing.output
    assert (tmp_path / "artifacts" / "indexes" / "hierarchical" / "parents.jsonl").exists()

    res_bench = runner.invoke(
        app,
        ["benchmark", "--no-rebuild", "--fake-embeddings", *root_args],
    )
    assert res_bench.exit_code == 0, res_bench.output
    assert (tmp_path / "artifacts" / "reports" / "results.csv").exists()
    assert (tmp_path / "artifacts" / "reports" / "ablation.csv").exists()
    assert (tmp_path / "docs" / "images" / "retrieval_metrics_comparison.png").exists()

    res_query = runner.invoke(
        app,
        ["query", "BAAI/bge-small-en-v1.5", "--strategy", "recursive", "--top-k", "2", "--fake-embeddings", *root_args],
    )
    assert res_query.exit_code == 0, res_query.output

    res_inspect = runner.invoke(
        app,
        ["inspect", "--strategy", "structure_aware", "--limit", "2", *root_args],
    )
    assert res_inspect.exit_code == 0, res_inspect.output
