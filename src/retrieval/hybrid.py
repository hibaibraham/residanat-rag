# fusion RRF des deux
"""Hybrid retrieval with reciprocal rank fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict

from src.common.schemas import Chunk, RetrievedChunk, Retriever


class HybridRetriever:
    """score(d) = sum over retrievers of 1 / (rrf_k + rank(d)).

    Uses ranks only, since BM25 and cosine scores are not on the same scale.
    """

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, candidates: int = 50):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.candidates = candidates

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for hit in retriever.search(query, max(k, self.candidates)):
                scores[hit.chunk.id] += 1 / (self.rrf_k + hit.rank)
                chunks[hit.chunk.id] = hit.chunk
        top = sorted(scores, key=lambda cid: -scores[cid])[:k]
        return [
            RetrievedChunk(chunk=chunks[cid], score=scores[cid], rank=r)
            for r, cid in enumerate(top, start=1)
        ]
