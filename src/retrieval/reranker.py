# cross-encoder multilingue.
"""Cross-encoder reranking on top of any retriever."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from src.common.schemas import RetrievedChunk, Retriever
from src.retrieval.corpus import indexed_text

# Multilingual (FR/AR/EN) and light enough for CPU.
# Heavier alternative to compare on GPU: BAAI/bge-reranker-v2-m3.
DEFAULT_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class PairScorer(Protocol):
    def predict(self, sentences: list[tuple[str, str]], **kwargs) -> Sequence[float]: ...


class RerankedRetriever:
    def __init__(
        self,
        base: Retriever,
        model_name: str = DEFAULT_MODEL,
        candidates: int = 20,
        scorer: PairScorer | None = None,
    ):
        self.base = base
        self.candidates = candidates
        if scorer is None:
            from sentence_transformers import CrossEncoder  # slow import

            scorer = CrossEncoder(model_name, max_length=512)
        self.scorer = scorer

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        hits = self.base.search(query, max(k, self.candidates))
        if not hits:
            return []
        scores = self.scorer.predict(
            [(query, indexed_text(h.chunk)) for h in hits], show_progress_bar=False
        )
        ranked = sorted(zip(hits, scores, strict=False), key=lambda pair: -float(pair[1]))[:k]
        return [
            RetrievedChunk(chunk=h.chunk, score=float(s), rank=r)
            for r, (h, s) in enumerate(ranked, start=1)
        ]
