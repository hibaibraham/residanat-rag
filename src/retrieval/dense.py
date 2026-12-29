# multilingual-e5-small, avec les embeddings gardés en cache dans indexes/.
"""Multilingual dense retrieval: exact cosine search, embeddings cached on disk."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from src.common import config
from src.common.schemas import Chunk, RetrievedChunk
from src.retrieval.corpus import indexed_text

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Encoder(Protocol):
    def encode(self, sentences: list[str], **kwargs) -> np.ndarray: ...


class DenseRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = DEFAULT_MODEL,
        index_dir: Path | None = config.INDEX_DIR,  # None disables the cache
        batch_size: int = 32,
        encoder: Encoder | None = None,
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.batch_size = batch_size
        if encoder is None:
            from sentence_transformers import SentenceTransformer  # slow import

            encoder = SentenceTransformer(model_name)
        self.encoder = encoder
        # E5 models are trained with these prefixes; BGE-M3 takes raw text.
        is_e5 = "e5" in model_name.lower()
        self._query_prefix = "query: " if is_e5 else ""
        self._passage_prefix = "passage: " if is_e5 else ""
        self.embeddings = self._load_or_build(index_dir)

    def _encode(self, texts: list[str], progress: bool = False) -> np.ndarray:
        return np.asarray(
            self.encoder.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=progress,
            ),
            dtype=np.float32,
        )

    def _load_or_build(self, index_dir: Path | None) -> np.ndarray:
        texts = [self._passage_prefix + indexed_text(c) for c in self.chunks]
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        path = None
        if index_dir is not None:
            # Keyed by content: changing the chunks or the model never reuses old vectors.
            h = hashlib.sha256(self.model_name.encode())
            for t in texts:
                h.update(b"\0" + t.encode("utf-8"))
            path = Path(index_dir) / f"dense_{h.hexdigest()[:16]}.npy"
            if path.exists():
                return np.load(path)
        embeddings = self._encode(texts, progress=len(texts) > 1000)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, embeddings)
        return embeddings

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        scores = self.embeddings @ self._encode([self._query_prefix + query])[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(order, start=1)
        ]
