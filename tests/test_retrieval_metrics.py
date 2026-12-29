"""Offline tests for retrieval evaluation metrics."""

import math

from src.common.schemas import Chunk, Question, RetrievedChunk
from src.eval.retrieval_metrics import (
    evaluate_retriever,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class StubRetriever:
    def __init__(self, mapping: dict[str, list[str]]):
        self.mapping = mapping

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        ids = self.mapping.get(query, [])[:k]
        return [
            RetrievedChunk(
                chunk=Chunk(id=cid, text=cid, source="wikipedia_fr", doc_title=cid.split("#")[0]),
                score=1.0 / r,
                rank=r,
            )
            for r, cid in enumerate(ids, start=1)
        ]


def test_pointwise_metrics():
    retrieved = ["a#1", "b#1", "c#1", "d#1"]
    gold = ["b#1", "d#1"]

    assert recall_at_k(retrieved, gold, 1) == 0.0
    assert recall_at_k(retrieved, gold, 2) == 0.5
    assert recall_at_k(retrieved, gold, 4) == 1.0
    assert precision_at_k(retrieved, gold, 2) == 0.5
    assert precision_at_k(retrieved, gold, 4) == 0.5
    assert hit_at_k(retrieved, gold, 1) == 0.0
    assert hit_at_k(retrieved, gold, 2) == 1.0
    assert reciprocal_rank(retrieved, gold) == 0.5

    expected_ndcg = (1 / math.log2(3) + 1 / math.log2(5)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k(retrieved, gold, 4), expected_ndcg, rel_tol=1e-6)


def test_evaluate_retriever_breakdowns_and_skipped():
    retriever = StubRetriever(
        {
            "Q1": ["wiki:Diabete#1", "wiki:HTA#1"],
            "Q2": ["wiki:Asthme#2", "wiki:Asthme#1"],
            "Q3": ["wiki:AVC#2", "wiki:AVC#1"],
        }
    )
    questions = [
        Question(
            id="q1",
            text="Q1",
            lang="fr",
            type="open",
            gold_chunk_ids=["wiki:Diabete#1"],
            module="endocrinologie",
        ),
        Question(
            id="q2",
            text="Q2",
            lang="en",
            type="open",
            gold_chunk_ids=["wiki:Asthme#1"],
            module="pneumologie",
        ),
        Question(
            id="q3",
            text="Q3",
            lang="ar",
            type="open",
            gold_chunk_ids=["wiki:AVC#9"],
            module="neurologie",
        ),
        Question(
            id="q_unans",
            text="Unanswerable",
            lang="fr",
            type="open",
            answerable=False,
            gold_chunk_ids=[],
        ),
    ]

    report = evaluate_retriever(retriever, questions, k_values=(1, 2))
    assert report["skipped"] == 1
    assert report["overall"]["n_questions"] == 3.0
    # MRR = (1.0 + 0.5 + 0.0) / 3 = 0.5
    assert math.isclose(report["overall"]["mrr"], 0.5, abs_tol=1e-6)
    assert report["by_lang"]["fr"]["recall@1"] == 1.0
    assert report["by_lang"]["en"]["recall@2"] == 1.0
    assert report["by_lang"]["ar"]["recall@2"] == 0.0

    # Document-level evaluation should match wiki:AVC#2 against wiki:AVC#9
    doc_report = evaluate_retriever(retriever, questions, k_values=(1, 2), doc_level=True)
    assert doc_report["by_lang"]["ar"]["recall@1"] == 1.0
