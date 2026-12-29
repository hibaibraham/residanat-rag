"""Document chunking strategies producing ``src.common.schemas.Chunk`` records."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from src.common.schemas import Chunk


def save_chunks(chunks: Iterable[Chunk], out_path: str | Path) -> int:
    """Write chunks as JSONL (compatible with ``src.retrieval.corpus.load_chunks``)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")
            count += 1
    return count


__all__ = ["save_chunks"]
