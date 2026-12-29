# recherche par mots-clés, gère les accents et l'arabe.
"""BM25 (Okapi) over an inverted index."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np

from src.retrieval.corpus import indexed_text
from src.schemas.chunk import Chunk, RetrievedChunk

# Decimals stay whole ("7,5"). Arabic diacritics are not \w, so they are listed
# explicitly, otherwise a vocalised word would be split into single letters.
_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)+|[\wً-ٰٟ]+")
_LATIN_ACCENTS_RE = re.compile(r"[̀-ͯ]")

_STOPWORDS = set(
    # French (accents already stripped); single letters come from elisions: l', d'...
    "a au aux avec c ce ces cette d dans de des du elle elles en est et il ils j je l la le "
    "les leur leurs lui m mais n ne nous on ou par pas pour qu que quel quelle quelles quels "
    "qui s sa se ses son sont sur t un une vous y "
    # English
    "an and are as at be by for from how in is it of or that the this to was what when "
    "which with".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, drop Latin accents and stopwords. Arabic letters are left untouched:
    Arabic normalisation is a separate experiment."""
    text = _LATIN_ACCENTS_RE.sub("", unicodedata.normalize("NFD", text.lower()))
    # NFC recomposes Arabic letters (alef + hamza) that NFD split apart.
    text = unicodedata.normalize("NFC", text)
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOPWORDS]


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        n = len(chunks)
        lengths = np.zeros(n, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, chunk in enumerate(chunks):
            tokens = tokenize(indexed_text(chunk))
            lengths[i] = len(tokens)
            for term, tf in Counter(tokens).items():
                postings[term].append((i, tf))

        # Query-independent, so every term weight is computed once here.
        norm = k1 * (1 - b + b * lengths / max(float(lengths.mean()) if n else 0.0, 1.0))
        self._index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, plist in postings.items():
            ids = np.array([i for i, _ in plist], dtype=np.int64)
            tf = np.array([f for _, f in plist], dtype=np.float32)
            idf = np.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            self._index[term] = (ids, idf * tf * (k1 + 1) / (tf + norm[ids]))

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        for term in tokenize(query):
            if term in self._index:
                ids, weights = self._index[term]
                scores[ids] += weights
        order = np.argsort(-scores, kind="stable")[:k]
        # No shared term means no result, rather than arbitrary chunks at score 0.
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(order, start=1)
            if scores[i] > 0
        ]
