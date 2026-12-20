"""Base retriever interface.
Owner: Rihem (R2)
Contract frozen after 29 Nov 2026 - all retrievers must implement this protocol.
"""
from typing import Protocol

from src.schemas.chunk import RetrievedChunk


class Retriever(Protocol):
    """Protocol that all retrievers (BM25, dense, hybrid, reranker) must implement.
    
    This allows them to be used interchangeably throughout the system.
    """
    
    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Search for relevant chunks.
        
        Args:
            query: The search query text
            k: Maximum number of results to return
            
        Returns:
            List of retrieved chunks with scores and ranks, ordered by relevance
        """
        ...
