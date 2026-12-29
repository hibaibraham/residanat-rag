"""Structure-aware chunking for Wikipedia articles and clinical guidelines.

Splits documents along Markdown/Wiki headings (``##``, ``###``) and guideline
recommendation boundaries, preserving section breadcrumbs in ``Chunk.section``
and page numbers in ``Chunk.page`` when available.

Usage:
    python -m src.chunking.structure data/processed/wiki_docs.jsonl \
        --output data/processed/chunks_structure.jsonl --max-words 260 --overlap-words 40
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from pathlib import Path

from src.chunking import save_chunks
from src.common.schemas import Chunk
from src.ingestion.wiki_extract import RawDocument, load_documents

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_RECO_HEADING_RE = re.compile(
    r"^(?:(?:Recommandation|Recommendation|Grade|Tableau|Table)\s+[\dA-Z][\d.]*[:.\-–]?\s*.*)$",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+(?=[A-ZÀ-ÖØ-Þ\u0600-\u06FF\d\-])")


def _parse_sections(text: str) -> list[tuple[str | None, str]]:
    """Split text into ``(section_breadcrumb, body)`` pairs."""
    sections: list[tuple[str | None, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []

    def current_section() -> str | None:
        if not heading_stack:
            return None
        return " > ".join(title for _, title in heading_stack)

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_section(), body))
        buffer.clear()

    for line in text.splitlines():
        stripped = line.strip()
        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            flush()
            level = len(md_match.group(1))
            title = md_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue

        if _RECO_HEADING_RE.match(stripped) and buffer:
            flush()
            # Keep the recommendation line attached to the new chunk body.
            buffer.append(stripped)
            continue

        buffer.append(line)

    flush()
    return sections


def _split_long_block(text: str, max_words: int, overlap_words: int) -> list[str]:
    """Split an oversized section on paragraph/sentence boundaries with overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para.split()) <= max_words:
            units.append(para)
        else:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if len(sent.split()) <= max_words:
                    units.append(sent)
                else:
                    # Fallback word-window split for very long run-on blocks.
                    words = sent.split()
                    step = max(1, max_words - overlap_words)
                    for start in range(0, len(words), step):
                        units.append(" ".join(words[start : start + max_words]))
                        if start + max_words >= len(words):
                            break

    if not units:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for unit in units:
        u_words = len(unit.split())
        if current and current_words + u_words > max_words:
            chunks.append("\n".join(current).strip())
            # Seed next chunk with trailing overlap units when they fit nicely.
            if overlap_words > 0:
                carry: list[str] = []
                carry_words = 0
                for prev in reversed(current):
                    pw = len(prev.split())
                    if carry and carry_words + pw > overlap_words:
                        break
                    carry.append(prev)
                    carry_words += pw
                    if carry_words >= overlap_words:
                        break
                current = list(reversed(carry))
                current_words = carry_words
            else:
                current = []
                current_words = 0

        current.append(unit)
        current_words += u_words

    if current:
        chunks.append("\n".join(current).strip())

    return chunks


def _merge_small_pieces(pieces: list[str], min_words: int, max_words: int) -> list[str]:
    """Merge tiny adjacent fragments inside the same section when under ``max_words``."""
    if len(pieces) <= 1 or min_words <= 0:
        return pieces

    merged: list[str] = []
    for piece in pieces:
        pw = len(piece.split())
        if (
            merged
            and (len(merged[-1].split()) < min_words or pw < min_words)
            and len(merged[-1].split()) + pw <= max_words
        ):
            merged[-1] = f"{merged[-1]}\n{piece}"
            continue
        merged.append(piece)
    return merged


def chunk_document_structure(
    doc: RawDocument,
    max_words: int = 260,
    overlap_words: int = 40,
    min_words: int = 25,
) -> list[Chunk]:
    """Split a ``RawDocument`` respecting headings, recommendations, and pages."""
    if max_words <= 0:
        raise ValueError(f"max_words must be positive, got {max_words}")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError(
            f"overlap_words must satisfy 0 <= overlap_words < max_words, got {overlap_words}"
        )

    segments: list[tuple[int | None, str]] = (
        [(page_no, page_text) for page_no, page_text in doc.pages if page_text.strip()]
        if doc.pages
        else [(None, doc.text)]
    )

    result: list[Chunk] = []
    idx = 0

    for page_no, seg_text in segments:
        sections = _parse_sections(seg_text)
        for section_name, body in sections:
            raw_pieces = _split_long_block(body, max_words=max_words, overlap_words=overlap_words)
            pieces = _merge_small_pieces(raw_pieces, min_words=min_words, max_words=max_words)
            for piece in pieces:
                if not piece.strip():
                    continue
                idx += 1
                result.append(
                    Chunk(
                        id=f"{doc.id}#{idx}",
                        text=piece,
                        source=doc.source,
                        doc_title=doc.title,
                        section=section_name,
                        page=page_no,
                        lang=doc.lang,
                        version=doc.version,
                        url=doc.url,
                        module=doc.module,
                    )
                )
    return result


def chunk_documents_structure(
    docs: Iterable[RawDocument],
    max_words: int = 260,
    overlap_words: int = 40,
    min_words: int = 25,
) -> list[Chunk]:
    """Chunk an iterable of documents using structure-aware splitting."""
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document_structure(
                doc,
                max_words=max_words,
                overlap_words=overlap_words,
                min_words=min_words,
            )
        )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chunk documents using structure-aware boundaries."
    )
    parser.add_argument("input", type=Path, help="Input RawDocument JSONL file")
    parser.add_argument(
        "--output", "-o", type=Path, default=Path("data/processed/chunks_structure.jsonl")
    )
    parser.add_argument("--max-words", type=int, default=260)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--min-words", type=int, default=25)
    args = parser.parse_args()

    docs = load_documents(args.input)
    chunks = chunk_documents_structure(
        docs,
        max_words=args.max_words,
        overlap_words=args.overlap_words,
        min_words=args.min_words,
    )
    count = save_chunks(chunks, args.output)
    print(f"Wrote {count} structure chunks from {len(docs)} documents to {args.output}")


if __name__ == "__main__":
    main()
