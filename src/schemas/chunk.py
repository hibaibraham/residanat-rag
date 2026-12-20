"""Chunk schema and retrieval result.
Owner: Rihem (R2)
Contract frozen after 29 Nov 2026 - changes require approval from both team members.
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field

Lang = Literal["fr", "en", "ar", "darija"]


class Chunk(BaseModel):
    """A text chunk from the corpus with metadata."""
    
    id: str = Field(..., description="Unique identifier, e.g. 'wiki:Diabète_de_type_2#3'")
    text: str = Field(..., description="The actual text content")
    source: str = Field(..., description="Source corpus: 'wikipedia_fr', 'who', 'kdigo_2024', etc.")
    doc_title: str = Field(..., description="Title of the source document")
    section: Optional[str] = Field(None, description="Section name within the document")
    page: Optional[int] = Field(None, description="Page number for PDF sources")
    lang: Lang = Field("fr", description="Language of the content")
    version: Optional[str] = Field(None, description="Dump date or guideline version")
    url: Optional[str] = Field(None, description="Source URL if available")
    module: Optional[str] = Field(None, description="Résidanat module (cardiology, neurology, etc.)")


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever with score and rank."""
    
    chunk: Chunk = Field(..., description="The retrieved chunk")
    score: float = Field(..., description="Retrieval score (higher is better)")
    rank: int = Field(..., description="Rank in the result list (1-indexed)")
