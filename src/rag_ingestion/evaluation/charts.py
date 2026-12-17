"""Publication-grade Matplotlib visualization charts saved to docs/images/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from rag_ingestion.schemas import AblationResult, StrategyMetrics

_PALETTE = [
    "#2563EB",  # Blue
    "#0D9488",  # Teal
    "#D97706",  # Amber
    "#7C3AED",  # Violet
    "#DC2626",  # Red
]


def _display_name(m: StrategyMetrics) -> str:
    if m.strategy == "hierarchical":
        return "hierarchical\n(parent)" if m.eval_mode == "parent_resolved" else "hierarchical\n(child)"
    return m.strategy.replace("_", "\n")


def generate_benchmark_charts(
    *,
    strategy_metrics: list[StrategyMetrics],
    ablation_results: list[AblationResult],
    charts_dir: Path,
) -> list[Path]:
    """Render all benchmark and ablation PNG charts into `charts_dir`."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    primary = [
        m
        for m in strategy_metrics
        if not (m.strategy == "hierarchical" and m.eval_mode == "child_only")
    ]
    saved_paths: list[Path] = []

    # Chart 1: Retrieval Metrics Comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=200)
    labels = [_display_name(m) for m in primary]
    x = np.arange(len(labels))
    metric_specs = [
        ("Hit@1", [m.hit_at_1 for m in primary], _PALETTE[0]),
        ("Hit@3", [m.hit_at_3 for m in primary], _PALETTE[1]),
        ("Hit@5", [m.hit_at_5 for m in primary], _PALETTE[2]),
        ("MRR", [m.mrr for m in primary], _PALETTE[3]),
        ("NDCG@5", [m.ndcg_at_5 for m in primary], _PALETTE[4]),
    ]
    width = 0.15
    for i, (label, values, color) in enumerate(metric_specs):
        offset = (i - 2) * width
        bars = ax.bar(x + offset, values, width=width, label=label, color=color, alpha=0.92)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_title("Retrieval Quality Across 6 Chunking Strategies (24 Golden Queries)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=False)
    fig.tight_layout()
    chart1 = charts_dir / "retrieval_metrics_comparison.png"
    fig.savefig(chart1, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(chart1)

    # Chart 2: Chunk Size Distribution & Mid-Sentence Break Rate + Ingestion Time
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)

    means = [m.char_mean for m in primary]
    p95s = [m.char_p95 for m in primary]
    w2 = 0.35
    b1 = ax_left.bar(x - w2 / 2, means, width=w2, label="Mean Chars", color="#2563EB")
    b2 = ax_left.bar(x + w2 / 2, p95s, width=w2, label="P95 Chars", color="#93C5FD")
    ax_left.axhline(500, color="#DC2626", linestyle="--", linewidth=1.2, label="500-char Target")
    ax_left.set_xticks(x)
    ax_left.set_xticklabels(labels, fontsize=8.5)
    ax_left.set_ylabel("Characters")
    ax_left.set_title("Chunk Length Distribution (Mean vs P95)")
    ax_left.grid(axis="y", linestyle="--", alpha=0.35)
    ax_left.legend(frameon=False, fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_left.annotate(
            f"{int(round(h))}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    break_pcts = [m.mid_sentence_break_rate * 100.0 for m in primary]
    ingest_secs = [m.ingestion_time_sec for m in primary]
    b3 = ax_right.bar(x - w2 / 2, break_pcts, width=w2, label="Mid-Sentence Break %", color="#D97706")
    ax_right_twin = ax_right.twinx()
    ax_right_twin.spines["top"].set_visible(False)
    b4 = ax_right_twin.bar(
        x + w2 / 2,
        ingest_secs,
        width=w2,
        label="Ingestion Time (s)",
        color="#0D9488",
        alpha=0.88,
    )
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(labels, fontsize=8.5)
    ax_right.set_ylabel("Mid-Sentence Break Rate (%)", color="#B45309")
    ax_right_twin.set_ylabel("Ingestion Time (seconds)", color="#0F766E")
    ax_right.set_title("Boundary Quality vs Ingestion Speed")
    ax_right.grid(axis="y", linestyle="--", alpha=0.35)
    ax_right.set_ylim(0, max(105.0, (max(break_pcts) if break_pcts else 50.0) * 1.2))
    ax_right_twin.set_ylim(0, max(1.0, (max(ingest_secs) if ingest_secs else 1.0) * 1.25))

    for bar in b3:
        h = bar.get_height()
        ax_right.annotate(
            f"{h:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for bar in b4:
        h = bar.get_height()
        ax_right_twin.annotate(
            f"{h:.2f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    lines1, labels1 = ax_right.get_legend_handles_labels()
    lines2, labels2 = ax_right_twin.get_legend_handles_labels()
    ax_right.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False, fontsize=8.5)

    fig.tight_layout()
    chart2 = charts_dir / "chunk_distribution_and_breaks.png"
    fig.savefig(chart2, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(chart2)

    # Chart 3: Recursive Chunk-Size & Overlap Ablation
    if ablation_results:
        fig, (ax_ab1, ax_ab2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=200)
        ab_labels = [f"{r.chunk_size}/{r.chunk_overlap}" for r in ablation_results]
        ax_x = np.arange(len(ab_labels))

        ax_ab1.plot(ax_x, [r.hit_at_5 for r in ablation_results], marker="o", linewidth=2, label="Hit@5", color="#2563EB")
        ax_ab1.plot(ax_x, [r.ndcg_at_5 for r in ablation_results], marker="s", linewidth=2, label="NDCG@5", color="#0D9488")
        ax_ab1.plot(ax_x, [r.mrr for r in ablation_results], marker="^", linewidth=2, label="MRR", color="#7C3AED")
        ax_ab1.set_xticks(ax_x)
        ax_ab1.set_xticklabels(ab_labels)
        ax_ab1.set_ylim(0.0, 1.08)
        ax_ab1.set_xlabel("Chunk Size / Overlap (chars)")
        ax_ab1.set_ylabel("Retrieval Score")
        ax_ab1.set_title("Recursive Ablation: Retrieval Metrics")
        ax_ab1.grid(True, linestyle="--", alpha=0.35)
        ax_ab1.legend(frameon=False)

        chunk_counts = [r.chunk_count for r in ablation_results]
        bars_ab = ax_ab2.bar(ax_x, chunk_counts, color="#3B82F6", width=0.5)
        ax_ab2.set_xticks(ax_x)
        ax_ab2.set_xticklabels(ab_labels)
        ax_ab2.set_xlabel("Chunk Size / Overlap (chars)")
        ax_ab2.set_ylabel("Total Chunks Produced")
        ax_ab2.set_title("Recursive Ablation: Index Granularity")
        ax_ab2.grid(axis="y", linestyle="--", alpha=0.35)
        for bar in bars_ab:
            h = bar.get_height()
            ax_ab2.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

        fig.tight_layout()
        chart3 = charts_dir / "recursive_ablation_curve.png"
        fig.savefig(chart3, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(chart3)

    return saved_paths
