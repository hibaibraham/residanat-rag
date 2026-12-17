"""Load chunks produced by the chunking step (JSONL, one Chunk per line)."""
from __future__ import annotations

from pathlib import Path

from src.common.schemas import Chunk


def load_chunks(path: str | Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        chunks = [Chunk.model_validate_json(line) for line in f if line.strip()]
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError(f"Duplicate chunk ids in {path}")
    return chunks


def indexed_text(chunk: Chunk) -> str:
    """Text seen by every retriever: a chunk often omits the disease it is about."""
    head = " - ".join(p for p in (chunk.doc_title, chunk.section) if p)
    return f"{head}\n{chunk.text}"
