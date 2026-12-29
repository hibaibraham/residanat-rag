"""Retrieval settings read from ``configs/retrieval/*.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from src.common import config
from src.common.schemas import Chunk, Retriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import load_chunks
from src.retrieval.dense import DEFAULT_MODEL as DEFAULT_DENSE
from src.retrieval.dense import DenseRetriever
from src.retrieval.factory import RetrieverName
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import DEFAULT_MODEL as DEFAULT_RERANKER
from src.retrieval.reranker import RerankedRetriever

FINAL_CONFIG = config.ROOT / "configs" / "retrieval" / "final.yaml"

Chunking = Literal["fixed", "structure"]


class RetrievalParams(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in the YAML must not pass silently

    dense_model: str = DEFAULT_DENSE
    rerank_model: str = DEFAULT_RERANKER
    rrf_k: int = 60
    fusion_candidates: int = 50
    rerank_candidates: int = 20


class RetrievalConfig(RetrievalParams):
    chunking: Chunking
    retriever: RetrieverName


def chunks_path(chunking: Chunking) -> Path:
    return config.PROCESSED_DIR / f"chunks_{chunking}.jsonl"


def build_retrievers(
    names: list[RetrieverName], chunks: list[Chunk], params: RetrievalParams
) -> dict[str, Retriever]:
    """Build several configurations, loading each model and index only once."""
    built: dict[str, Retriever] = {}
    if set(names) - {"dense"}:
        built["bm25"] = BM25Retriever(chunks)
    if set(names) - {"bm25"}:
        built["dense"] = DenseRetriever(chunks, params.dense_model)
    if {"hybrid", "hybrid_rerank"} & set(names):
        built["hybrid"] = HybridRetriever(
            [built["bm25"], built["dense"]],
            rrf_k=params.rrf_k,
            candidates=params.fusion_candidates,
        )
    if "hybrid_rerank" in names:
        built["hybrid_rerank"] = RerankedRetriever(
            built["hybrid"], params.rerank_model, candidates=params.rerank_candidates
        )
    return {name: built[name] for name in names}


def load_retriever(path: str | Path = FINAL_CONFIG) -> Retriever:
    """Retriever described by a config file (default: the one selected on dev)."""
    with open(path, encoding="utf-8") as f:
        cfg = RetrievalConfig.model_validate(yaml.safe_load(f))
    chunks = load_chunks(chunks_path(cfg.chunking))
    return build_retrievers([cfg.retriever], chunks, cfg)[cfg.retriever]
