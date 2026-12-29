"""Rebuild the nDCG@10 scores and the intervals over BM25 from the per-query scores and draw assets/gain-*.svg.

Standard library only: no model, no dataset and no GPU. Exits with 1 if a published number does not match.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrieval.metrics import paired_bootstrap

BASE = "BM25"
NAMES = {
    "dense (e5)": "E5 dense",
    "hybrid (RRF)": "E5 hybrid",
    "hybrid + rerank": "E5 hybrid + rerank",
    "dense (Qwen3)": "Qwen3 dense",
    "hybrid (Qwen3)": "Qwen3 hybrid",
}
TITLES = {"scifact": "SciFact, scientific claims", "nfcorpus": "NFCorpus, medical", "fiqa": "FiQA, financial questions"}
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "mark": "#257de0", "null": "#8c959f"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "grid": "#3d444d", "mark": "#338ced", "null": "#7d8590"},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH, LEFT, RIGHT, LOW, HIGH = 640, 190, 566, -0.05, 0.25


def mismatches(results: dict) -> list[str]:
    problems = []
    for dataset, methods in results["summary"].items():
        runs = results["per_query"][dataset]["runs"]
        for method, row in methods.items():
            scores = runs[method]["ndcg"]
            gain, interval = paired_bootstrap(runs[BASE]["ndcg"], scores)
            pairs = [(sum(scores) / len(scores), row["ndcg@10"]), (gain, row["gain_over_bm25"])]
            pairs += list(zip(interval, row["gain_ci"], strict=True))
            if not all(math.isclose(a, b, abs_tol=1e-9) for a, b in pairs):
                problems.append(f"{dataset}, {method}: published numbers do not match the per-query scores")
    return problems


def x(value: float) -> float:
    return LEFT + (value - LOW) / (HIGH - LOW) * (RIGHT - LEFT)


def chart(summary: dict, theme: dict) -> str:
    def text(px, py, words, size=15, fill="ink", anchor="start", weight=400):
        return (
            f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{theme[fill]}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
        )

    body = [text(0, 20, "Gain in nDCG@10 over BM25", 19, weight=600)]
    body.append(text(0, 43, "Dot: mean. Line: paired 95% interval. Grey: the interval covers zero.", 14, "muted"))
    y, rows = 78, []
    for dataset, methods in summary.items():
        rows.append(text(0, y, TITLES[dataset], 15, weight=600))
        y += 25
        for method, row in methods.items():
            if method == BASE:
                continue
            low, high = row["gain_ci"]
            fill = theme["null"] if low <= 0 <= high else theme["mark"]
            rows.append(text(0, y + 5, NAMES[method], 15, "muted"))
            rows.append(
                f'<line x1="{x(low):.1f}" x2="{x(high):.1f}" y1="{y}" y2="{y}" stroke="{fill}" '
                f'stroke-width="2" stroke-linecap="round"/>'
                f'<circle cx="{x(row["gain_over_bm25"]):.1f}" cy="{y}" r="5" fill="{fill}"/>'
            )
            rows.append(text(WIDTH, y + 5, f"{row['gain_over_bm25']:+.3f}", 15, anchor="end"))
            y += 24
        y += 14
    bottom = y - 22
    for tick in (0.0, 0.1, 0.2):
        ink = "muted" if tick == 0 else "grid"
        body.append(f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="58" y2="{bottom}" stroke="{theme[ink]}"/>')
        body.append(text(x(tick), bottom + 19, "BM25" if tick == 0 else f"+{tick:.1f}", 14, "muted", "middle"))
    label = "Gain in nDCG@10 over BM25 for five retrieval methods on three BEIR datasets, with 95% intervals"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 28}" width="{WIDTH}" '
        f'height="{bottom + 28}" role="img" aria-label="{label}" font-family="{FONT}">'
        + "".join(body + rows)
        + "</svg>\n"
    )


def main() -> int:
    results = json.loads((ROOT / "results" / "results.json").read_text())
    problems = mismatches(results)
    print("\n".join(problems) or "every score and interval matches the per-query scores")
    for name, theme in THEMES.items():
        (ROOT / "assets" / f"gain-{name}.svg").write_text(chart(results["summary"], theme))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
