import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from retrieval.experiments import DATASETS, METHODS, RESULTS

COLORS = ("#B08A30", "#0891B2", "#8B5CF6", "#D9548F")  # validated for contrast and colour blindness on the surface
SURFACE, INK, MUTED, GRID = "#0D0A1A", "#F5EFE6", "#A39FCB", "#221B45"


def figure(summary: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    width = 0.2
    for k, (method, color) in enumerate(zip(METHODS, COLORS, strict=True)):
        xs = [i + (k - 1.5) * width for i in range(len(DATASETS))]
        values = [summary[d][method]["ndcg@10"] for d in DATASETS]
        bars = ax.bar(xs, values, width - 0.02, color=color, label=method, zorder=2)
        ax.bar_label(bars, fmt="%.3f", color=INK, fontsize=6.5, padding=2)
    ax.set_xticks(range(len(DATASETS)), list(DATASETS))
    ax.set_ylabel("nDCG@10", color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right", ncols=2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def table(summary: dict) -> str:
    """Markdown table: nDCG@10, its gain over BM25 with a 95% paired interval, recall@100 and latency."""
    lines = [
        "| Dataset | Method | nDCG@10 | Gain over BM25 (95% CI) | Recall@100 | ms per query |",
        "|---|---|---|---|---|---|",
    ]
    for d in DATASETS:
        for method in METHODS:
            s = summary[d][method]
            gain = (
                ""
                if method == "BM25"
                else f"{s['gain_over_bm25']:+.3f} [{s['gain_ci'][0]:+.3f}, {s['gain_ci'][1]:+.3f}]"
            )
            lines.append(
                f"| {d} | {method} | {s['ndcg@10']:.3f} | {gain} | {s['recall@100']:.3f} | {s['ms_per_query']:.1f} |"
            )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(
        prog="python -m retrieval.plot", description="Draw the chart and print the table."
    ).parse_args(argv)
    summary = json.loads(RESULTS.read_text())["summary"]
    figure(summary, Path("assets/ndcg.png"))
    print(table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
