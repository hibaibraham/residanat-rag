"""Cross-lingual strategies on top of any retriever.

- ``direct``: the query is searched as written (multilingual embeddings do the work);
- ``translate``: the query is translated into the corpus language first;
- ``both``: both queries are searched and fused with reciprocal rank fusion, so a
  mistranslated term can still be found through the original wording.

A query already in the corpus language is never translated.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

from src.common.schemas import RetrievedChunk, Retriever
from src.crosslingual.arabic_norm import detect_lang, normalize_arabic
from src.crosslingual.translate import QueryTranslator

Mode = Literal["direct", "translate", "both"]


class CrossLingualRetriever:
    def __init__(
        self,
        base: Retriever,
        translator: QueryTranslator | None,
        mode: Mode = "translate",
        corpus_lang: str = "fr",
        normalize_ar: bool = False,
        rrf_k: int = 60,
    ):
        if mode != "direct" and translator is None:
            raise ValueError(f"mode {mode!r} needs a translator")
        self.base = base
        self.translator = translator
        self.mode = mode
        self.corpus_lang = corpus_lang
        self.normalize_ar = normalize_ar
        self.rrf_k = rrf_k
        self.last_queries: list[str] = []  # what was actually searched (diagnostics)

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        lang = detect_lang(query)
        if lang == "ar" and self.normalize_ar:
            query = normalize_arabic(query)
        if self.mode == "direct" or lang == self.corpus_lang:
            self.last_queries = [query]
            return self.base.search(query, k)
        translated = self.translator.translate(query)
        if self.mode == "translate":
            self.last_queries = [translated]
            return self.base.search(translated, k)
        self.last_queries = [query, translated]
        return rrf_fuse([self.base.search(q, k) for q in self.last_queries], k, self.rrf_k)


def rrf_fuse(
    result_lists: list[list[RetrievedChunk]], k: int, rrf_k: int = 60
) -> list[RetrievedChunk]:
    scores: dict[str, float] = defaultdict(float)
    chunks = {}
    for hits in result_lists:
        for h in hits:
            scores[h.chunk.id] += 1 / (rrf_k + h.rank)
            chunks[h.chunk.id] = h.chunk
    top = sorted(scores, key=lambda cid: -scores[cid])[:k]
    return [
        RetrievedChunk(chunk=chunks[cid], score=scores[cid], rank=r)
        for r, cid in enumerate(top, start=1)
    ]
