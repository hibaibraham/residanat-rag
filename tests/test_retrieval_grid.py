import json

import pytest
from pydantic import ValidationError

from src.common import config
from src.common.schemas import Chunk
from src.eval import retrieval_grid
from src.retrieval.config import RetrievalParams, build_retrievers

CHUNKS = [
    Chunk(id="wiki:Asthme#1", text="Salbutamol inhalé.", source="w", doc_title="Asthme"),
    Chunk(id="wiki:Coma#1", text="Score de Glasgow.", source="w", doc_title="Coma"),
]


def test_macro_mrr_averages_languages_and_sorts():
    rows = [
        {"chunking": "fixed", "retriever": "bm25", "mrr@10": 1.0},
        {"chunking": "fixed", "retriever": "bm25", "mrr@10": 0.0},
        {"chunking": "structure", "retriever": "dense", "mrr@10": 0.8},
    ]
    ranking = retrieval_grid.macro_mrr(rows)
    assert list(ranking.items()) == [(("structure", "dense"), 0.8), (("fixed", "bm25"), 0.5)]


def test_bootstrap_ci_contains_the_mean_and_is_reproducible():
    values = [0.0, 1.0] * 10
    low, high = retrieval_grid.bootstrap_ci(values)
    assert low < 0.5 < high
    assert (low, high) == retrieval_grid.bootstrap_ci(values)


def test_unknown_parameter_is_rejected():
    with pytest.raises(ValidationError):
        RetrievalParams(rrfk=10)


def test_bm25_alone_loads_no_model():
    assert list(build_retrievers(["bm25"], CHUNKS, RetrievalParams())) == ["bm25"]


def test_run_grid_scores_only_the_requested_split(tmp_path, monkeypatch):
    def question(qid, split):
        gold = {"doc_id": "wiki:Asthme", "quote": "Salbutamol inhalé"}
        base = {"id": qid, "text": "salbutamol ?", "lang": "fr", "type": "open"}
        return json.dumps({**base, "split": split, "gold_passage": gold})

    lines = [question("d", "dev"), question("t", "test")]
    (tmp_path / "fr_x.jsonl").write_text("\n".join(lines), "utf-8")
    monkeypatch.setattr(retrieval_grid, "question_files", lambda lang: [tmp_path / "fr_x.jsonl"])
    monkeypatch.setattr(retrieval_grid, "load_chunks", lambda path: CHUNKS)
    grid = retrieval_grid.GridConfig(
        chunkings=["fixed"],
        retrievers=["bm25"],
        languages=["fr"],
        k_values=[1, 10],
        params=RetrievalParams(),
    )
    summary, details = retrieval_grid.run_grid(grid, "dev")
    assert summary[0]["hit@1"] == 1.0
    assert [d["question_id"] for d in details] == ["d"]


def test_committed_grid_config_is_valid():
    grid = retrieval_grid.load_grid(config.ROOT / "configs" / "retrieval" / "grid.yaml")
    assert len(grid.retrievers) == 4


def test_selection_prefers_structure_only_when_tied():
    from scripts.run_retrieval_grid import select

    tied = {("fixed", "hybrid_rerank"): 0.668, ("structure", "hybrid_rerank"): 0.663}
    assert select(tied) == ("structure", "hybrid_rerank")
    clear = {("fixed", "hybrid_rerank"): 0.70, ("structure", "hybrid_rerank"): 0.60}
    assert select(clear) == ("fixed", "hybrid_rerank")
