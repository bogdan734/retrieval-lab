from retrieval.experiments import DATASETS, METHODS
from retrieval.plot import figure, table


def _summary():
    row = {"ndcg@10": 0.5, "recall@100": 0.8, "ms_per_query": 1.0, "gain_over_bm25": 0.02, "gain_ci": (0.01, 0.03)}
    return {d: {m: dict(row) for m in METHODS} for d in DATASETS}


def test_figure_writes_a_png(tmp_path):
    out = tmp_path / "c.png"
    figure(_summary(), out)
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_table_shows_the_gain_with_its_interval_except_for_bm25():
    text = table(_summary())
    assert "| scifact | BM25 | 0.500 |  | 0.800 | 1.0 |" in text
    assert "+0.020 [+0.010, +0.030]" in text


def test_plan_adds_what_the_missing_methods_depend_on():
    from retrieval.experiments import plan

    assert plan(["hybrid (Qwen3)"]) == ["BM25", "dense (Qwen3)", "hybrid (Qwen3)"]
    assert plan(["hybrid + rerank"]) == ["BM25", "dense (e5)", "hybrid (RRF)", "hybrid + rerank"]
