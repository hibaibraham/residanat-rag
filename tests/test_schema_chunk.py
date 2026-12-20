"""Tests for Chunk schema (R2)."""
import pytest
from pydantic import ValidationError

from src.schemas.chunk import Chunk, RetrievedChunk


def test_chunk_minimal():
    """Test chunk with minimal required fields."""
    chunk = Chunk(
        id="test:doc1#1",
        text="Le diabète de type 2 est une maladie métabolique.",
        source="wikipedia_fr",
        doc_title="Diabète de type 2"
    )
    assert chunk.id == "test:doc1#1"
    assert chunk.lang == "fr"  # default
    assert chunk.section is None


def test_chunk_full():
    """Test chunk with all fields."""
    chunk = Chunk(
        id="wiki:Hypertension#2",
        text="L'hypertension artérielle est définie par une PA ≥ 140/90 mmHg.",
        source="wikipedia_fr",
        doc_title="Hypertension artérielle",
        section="Définition",
        page=None,
        lang="fr",
        version="2024-11",
        url="https://fr.wikipedia.org/wiki/Hypertension_artérielle",
        module="cardiologie"
    )
    assert chunk.module == "cardiologie"
    assert chunk.url is not None


def test_chunk_validation_missing_required():
    """Test that missing required fields raises error."""
    with pytest.raises(ValidationError):
        Chunk(id="test", text="Some text")  # missing source and doc_title


def test_chunk_arabic():
    """Test Arabic chunk."""
    chunk = Chunk(
        id="ar:diabetes#1",
        text="السكري من النوع الثاني هو مرض استقلابي مزمن",
        source="wikipedia_ar",
        doc_title="السكري",
        lang="ar"
    )
    assert chunk.lang == "ar"


def test_retrieved_chunk():
    """Test RetrievedChunk wraps Chunk with score and rank."""
    chunk = Chunk(
        id="test:doc1#1",
        text="Test text",
        source="test",
        doc_title="Test Doc"
    )
    
    retrieved = RetrievedChunk(chunk=chunk, score=0.95, rank=1)
    assert retrieved.score == 0.95
    assert retrieved.rank == 1
    assert retrieved.chunk.id == "test:doc1#1"


def test_retrieved_chunk_ordering():
    """Test that retrieved chunks can be sorted by score."""
    chunk1 = Chunk(id="1", text="A", source="s", doc_title="D")
    chunk2 = Chunk(id="2", text="B", source="s", doc_title="D")
    chunk3 = Chunk(id="3", text="C", source="s", doc_title="D")
    
    results = [
        RetrievedChunk(chunk=chunk1, score=0.5, rank=3),
        RetrievedChunk(chunk=chunk2, score=0.9, rank=1),
        RetrievedChunk(chunk=chunk3, score=0.7, rank=2),
    ]
    
    sorted_results = sorted(results, key=lambda x: x.score, reverse=True)
    assert sorted_results[0].chunk.id == "2"
    assert sorted_results[1].chunk.id == "3"
    assert sorted_results[2].chunk.id == "1"
