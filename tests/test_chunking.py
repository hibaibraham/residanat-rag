"""Offline tests for fixed-size and structure-aware chunkers."""
from pathlib import Path

import pytest

from src.chunking import save_chunks
from src.chunking.fixed import chunk_document_fixed
from src.chunking.structure import chunk_document_structure
from src.ingestion.wiki_extract import RawDocument
from src.retrieval.corpus import load_chunks


def _sample_doc() -> RawDocument:
    intro = " ".join(f"mot{i}" for i in range(45))
    diag = " ".join(f"diag{i}" for i in range(40))
    traitement = " ".join(f"ttt{i}" for i in range(30))
    return RawDocument(
        id="wiki:Exemple_Medical",
        title="Exemple médical",
        text=(
            f"## Définition\n{intro}\n\n"
            f"## Diagnostic\n{diag}\n\n"
            f"### Traitement\n{traitement}"
        ),
        source="wikipedia_fr",
        lang="fr",
        version="2026-12",
        module="cardiologie",
    )


def test_fixed_chunking_overlap_and_schema_compatibility(tmp_path: Path):
    doc = _sample_doc()
    chunks = chunk_document_fixed(doc, chunk_size=30, overlap=10)
    assert len(chunks) >= 5
    assert chunks[0].id == "wiki:Exemple_Medical#1"
    assert chunks[0].module == "cardiologie"
    assert chunks[0].version == "2026-12"
    assert all(len(c.text.split()) <= 30 for c in chunks)

    # Verify overlap words carry over between consecutive chunks
    tail_first = chunks[0].text.split()[-10:]
    head_second = chunks[1].text.split()[:10]
    assert tail_first == head_second

    out = tmp_path / "chunks.jsonl"
    assert save_chunks(chunks, out) == len(chunks)
    reloaded = load_chunks(out)
    assert [c.id for c in reloaded] == [c.id for c in chunks]


def test_fixed_chunking_invalid_params():
    doc = _sample_doc()
    with pytest.raises(ValueError):
        chunk_document_fixed(doc, chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_document_fixed(doc, chunk_size=20, overlap=20)


def test_structure_chunking_preserves_section_breadcrumbs_and_splits_oversized():
    doc = _sample_doc()
    chunks = chunk_document_structure(doc, max_words=35, overlap_words=5, min_words=5)

    sections = [c.section for c in chunks]
    assert "Définition" in sections
    assert "Diagnostic" in sections
    assert "Diagnostic > Traitement" in sections
    assert chunks[0].id == "wiki:Exemple_Medical#1"
    assert len({c.id for c in chunks}) == len(chunks)


def test_structure_chunking_respects_pdf_pages_and_recommendations():
    doc = RawDocument(
        id="kdigo:2024",
        title="KDIGO 2024",
        text="",
        source="kdigo_2024",
        lang="fr",
        module="nephrologie",
        pages=[
            (
                12,
                (
                    "## Prise en charge\n"
                    "Recommandation 1.1: Utiliser un inhibiteur SGLT2 chez le patient CKD.\n"
                    "Recommandation 1.2: Surveiller le DFG et la kaliémie régulièrement."
                ),
            ),
            (
                13,
                "## Suivi\nContrôle biologique trimestriel recommandé chez les patients à risque.",
            ),
        ],
    )
    chunks = chunk_document_structure(doc, max_words=100, overlap_words=10, min_words=3)
    assert len(chunks) == 3
    assert chunks[0].page == 12
    assert chunks[1].page == 12
    assert chunks[2].page == 13
    assert chunks[0].section == "Prise en charge"
    assert chunks[2].section == "Suivi"
    assert "Recommandation 1.1" in chunks[0].text
    assert "Recommandation 1.2" in chunks[1].text
