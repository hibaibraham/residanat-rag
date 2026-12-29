"""Data schemas for the RAG system.

Re-exports from src.common.schemas for compatibility.
"""

from src.common.schemas import Answer, Chunk, Question, RetrievedChunk, Retriever

__all__ = ["Chunk", "RetrievedChunk", "Question", "Answer", "Retriever"]
