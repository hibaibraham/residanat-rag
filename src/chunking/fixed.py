"""Fixed-size word chunking with overlap.

Produces ``Chunk`` objects compatible with ``src.retrieval.corpus.load_chunks``.

Usage:
    python -m src.chunking.fixed data/processed/wiki_docs.jsonl \
        --output data/processed/chunks_fixed.jsonl --chunk-size 200 --overlap 40
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

from src.chunking import save_chunks
from src.common.schemas import Chunk
from src.ingestion.wiki_extract import RawDocument, load_documents


def _split_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    while start < len(words):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def chunk_document_fixed(
    doc: RawDocument,
    chunk_size: int = 200,
    overlap: int = 40,
    min_words: int = 10,
) -> list[Chunk]:
    """Split a single ``RawDocument`` into overlapping fixed-size word windows."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must satisfy 0 <= overlap < chunk_size, got {overlap}")

    segments: list[tuple[int | None, str]] = (
        [(page_no, page_text) for page_no, page_text in doc.pages if page_text.strip()]
        if doc.pages
        else [(None, doc.text)]
    )

    result: list[Chunk] = []
    idx = 0
    for page_no, seg_text in segments:
        pieces = _split_words(seg_text, chunk_size=chunk_size, overlap=overlap)
        for piece in pieces:
            word_count = len(piece.split())
            # Keep the only chunk of a short document; drop tiny trailing slivers.
            if word_count < min_words and result and len(pieces) > 1:
                continue
            idx += 1
            result.append(
                Chunk(
                    id=f"{doc.id}#{idx}",
                    text=piece,
                    source=doc.source,
                    doc_title=doc.title,
                    section=None,
                    page=page_no,
                    lang=doc.lang,
                    version=doc.version,
                    url=doc.url,
                    module=doc.module,
                )
            )
    return result


def chunk_documents_fixed(
    docs: Iterable[RawDocument],
    chunk_size: int = 200,
    overlap: int = 40,
    min_words: int = 10,
) -> list[Chunk]:
    """Chunk an iterable of documents using fixed-size word windows."""
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document_fixed(doc, chunk_size=chunk_size, overlap=overlap, min_words=min_words)
        )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk documents with fixed-size word windows.")
    parser.add_argument("input", type=Path, help="Input RawDocument JSONL file")
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("data/processed/chunks_fixed.jsonl")
    )
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=40)
    parser.add_argument("--min-words", type=int, default=10)
    args = parser.parse_args()

    docs = load_documents(args.input)
    chunks = chunk_documents_fixed(
        docs,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        min_words=args.min_words,
    )
    count = save_chunks(chunks, args.output)
    print(f"Wrote {count} fixed chunks from {len(docs)} documents to {args.output}")


if __name__ == "__main__":
    main()
