#build_retriever("hybrid_rerank", chunks), utilisable aussi en ligne de commande.

"""Build the four compared configurations by name.

Try one from the command line:
    python -m src.retrieval.factory data/processed/chunks.jsonl "question" --config hybrid
"""
from __future__ import annotations

import argparse
import sys
from typing import Literal, get_args

from src.common.schemas import Chunk, Retriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import load_chunks
from src.retrieval.dense import DEFAULT_MODEL, DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import RerankedRetriever

RetrieverName = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


def build_retriever(name: RetrieverName, chunks: list[Chunk],
                    dense_model: str = DEFAULT_MODEL) -> Retriever:
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks, dense_model)
    if name not in get_args(RetrieverName):
        raise ValueError(f"Unknown retriever: {name}")
    hybrid = HybridRetriever([BM25Retriever(chunks), DenseRetriever(chunks, dense_model)])
    return hybrid if name == "hybrid" else RerankedRetriever(hybrid)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chunks")
    parser.add_argument("query")
    parser.add_argument("--config", choices=get_args(RetrieverName), default="hybrid_rerank")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    retriever = build_retriever(args.config, load_chunks(args.chunks))
    for hit in retriever.search(args.query, args.k):
        print(f"{hit.rank}. {hit.score:.4f} [{hit.chunk.id}] {hit.chunk.text[:120]!r}")


if __name__ == "__main__":
    main()
