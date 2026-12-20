"""Tests for BM25 retriever (R7).
Due: Thursday Dec 3, 2026
Owner: Rihem
"""
import pytest
from src.schemas.chunk import Chunk
from src.retrieval.bm25 import BM25Retriever, tokenize


# Sample medical corpus for testing
@pytest.fixture
def medical_chunks():
    """Create a small medical corpus in French."""
    return [
        Chunk(
            id="wiki:Diabète_de_type_2#1",
            text="Le diabète de type 2 est une maladie métabolique chronique caractérisée par une hyperglycémie.",
            source="wikipedia_fr",
            doc_title="Diabète de type 2",
            lang="fr",
            module="endocrinologie"
        ),
        Chunk(
            id="wiki:Diabète_de_type_2#2",
            text="Le traitement du diabète de type 2 repose sur l'alimentation, l'activité physique et les médicaments.",
            source="wikipedia_fr",
            doc_title="Diabète de type 2",
            section="Traitement",
            lang="fr",
            module="endocrinologie"
        ),
        Chunk(
            id="wiki:Hypertension#1",
            text="L'hypertension artérielle est définie par une pression artérielle systolique ≥ 140 mmHg.",
            source="wikipedia_fr",
            doc_title="Hypertension artérielle",
            lang="fr",
            module="cardiologie"
        ),
        Chunk(
            id="wiki:Hypertension#2",
            text="Le traitement de l'hypertension comprend des modifications du mode de vie et des antihypertenseurs.",
            source="wikipedia_fr",
            doc_title="Hypertension artérielle",
            section="Traitement",
            lang="fr",
            module="cardiologie"
        ),
        Chunk(
            id="wiki:AVC#1",
            text="Un accident vasculaire cérébral survient lorsque la circulation sanguine vers le cerveau est interrompue.",
            source="wikipedia_fr",
            doc_title="Accident vasculaire cérébral",
            lang="fr",
            module="neurologie"
        ),
    ]


@pytest.fixture
def arabic_chunks():
    """Create a small corpus with Arabic text."""
    return [
        Chunk(
            id="ar:diabetes#1",
            text="السكري من النوع الثاني هو مرض استقلابي مزمن",
            source="wikipedia_ar",
            doc_title="السكري",
            lang="ar",
            module="endocrinologie"
        ),
        Chunk(
            id="ar:hypertension#1",
            text="ارتفاع ضغط الدم هو حالة طبية مزمنة",
            source="wikipedia_ar",
            doc_title="ارتفاع ضغط الدم",
            lang="ar",
            module="cardiologie"
        ),
    ]


class TestTokenize:
    """Test the tokenization function."""
    
    def test_tokenize_french_basic(self):
        """Test basic French tokenization."""
        tokens = tokenize("Le diabète de type 2")
        # Note: accents are removed by tokenize
        assert "diabete" in tokens
        assert "type" in tokens
        assert "2" in tokens
        # Stopwords removed
        assert "le" not in tokens
        assert "de" not in tokens
    
    def test_tokenize_removes_accents(self):
        """Test that Latin accents are removed."""
        tokens = tokenize("élève créé système")
        assert "eleve" in tokens
        assert "cree" in tokens
        assert "systeme" in tokens
    
    def test_tokenize_lowercase(self):
        """Test that text is lowercased."""
        tokens = tokenize("DIABÈTE Hypertension")
        assert "diabete" in tokens
        assert "hypertension" in tokens
    
    def test_tokenize_numbers_with_decimals(self):
        """Test that decimal numbers stay together."""
        tokens = tokenize("La glycémie est de 7,5 mmol/L")
        assert "7,5" in tokens
        assert "glycemie" in tokens
    
    def test_tokenize_arabic(self):
        """Test that Arabic text is preserved."""
        tokens = tokenize("السكري من النوع الثاني")
        # Arabic letters should be present (not split)
        assert len(tokens) > 0
        assert all(len(token) > 0 for token in tokens)
    
    def test_tokenize_mixed_french_arabic(self):
        """Test mixed language text."""
        tokens = tokenize("Le diabète السكري type 2")
        assert "diabete" in tokens
        assert "السكري" in tokens
        assert "type" in tokens
        assert "2" in tokens
    
    def test_tokenize_stopwords_removed(self):
        """Test that common stopwords are removed."""
        stopwords = ["le", "de", "et", "dans", "pour", "the", "and", "is"]
        for word in stopwords:
            tokens = tokenize(f"test {word} test")
            assert word not in tokens


class TestBM25Retriever:
    """Test the BM25 retriever."""
    
    def test_init_empty_corpus(self):
        """Test initialization with empty corpus."""
        retriever = BM25Retriever([])
        assert len(retriever.chunks) == 0
        assert len(retriever._index) == 0
    
    def test_init_builds_index(self, medical_chunks):
        """Test that index is built on initialization."""
        retriever = BM25Retriever(medical_chunks)
        assert len(retriever.chunks) == 5
        assert len(retriever._index) > 0
        # Check that medical terms are indexed
        assert "diabète" in retriever._index or "diabete" in retriever._index
        assert "hypertension" in retriever._index
    
    def test_search_exact_match(self, medical_chunks):
        """Test search with exact term match."""
        retriever = BM25Retriever(medical_chunks)
        results = retriever.search("diabète", k=10)
        
        # Should return diabetes-related chunks
        assert len(results) > 0
        # First result should be about diabetes
        assert "diabète" in results[0].chunk.text.lower() or "diabete" in results[0].chunk.text.lower()
        # Scores should be positive
        assert all(r.score > 0 for r in results)
        # Ranks should be sequential
        assert [r.rank for r in results] == list(range(1, len(results) + 1))
    
    def test_search_multiple_terms(self, medical_chunks):
        """Test search with multiple query terms."""
        retriever = BM25Retriever(medical_chunks)
        results = retriever.search("traitement diabète", k=5)
        
        assert len(results) > 0
        # Should prioritize chunks with both terms
        top_chunk = results[0].chunk
        text_lower = top_chunk.text.lower()
        # At least one term should match
        assert "traitement" in text_lower or "diabète" in text_lower or "diabete" in text_lower
    
    def test_search_no_match(self, medical_chunks):
        """Test search with no matching terms."""
        retriever = BM25Retriever(medical_chunks)
        results = retriever.search("kangourou", k=10)
        
        # Should return empty list (no chunks with score > 0)
        assert len(results) == 0
    
    def test_search_respects_k_parameter(self, medical_chunks):
        """Test that k parameter limits results."""
        retriever = BM25Retriever(medical_chunks)
        results = retriever.search("traitement", k=2)
        
        assert len(results) <= 2
    
    def test_search_ranking_by_relevance(self, medical_chunks):
        """Test that results are ranked by relevance (score)."""
        retriever = BM25Retriever(medical_chunks)
        results = retriever.search("diabète type 2", k=5)
        
        if len(results) > 1:
            # Scores should be in descending order
            scores = [r.score for r in results]
            assert scores == sorted(scores, reverse=True)
    
    def test_search_includes_doc_title(self, medical_chunks):
        """Test that doc_title is included in search (via indexed_text)."""
        retriever = BM25Retriever(medical_chunks)
        # Search for a term that's in the title but not the text
        results = retriever.search("vasculaire cérébral", k=10)
        
        # Should find the AVC chunk
        assert len(results) > 0
        assert any("vasculaire" in r.chunk.doc_title.lower() for r in results)
    
    def test_search_arabic_query(self, arabic_chunks):
        """Test search with Arabic query."""
        retriever = BM25Retriever(arabic_chunks)
        results = retriever.search("السكري", k=5)
        
        assert len(results) > 0
        assert "السكري" in results[0].chunk.text
    
    def test_search_case_insensitive(self, medical_chunks):
        """Test that search is case-insensitive."""
        retriever = BM25Retriever(medical_chunks)
        results_lower = retriever.search("diabète", k=5)
        results_upper = retriever.search("DIABÈTE", k=5)
        results_mixed = retriever.search("DiAbÈtE", k=5)
        
        # Should return same results regardless of case
        assert len(results_lower) == len(results_upper) == len(results_mixed)
        if len(results_lower) > 0:
            assert results_lower[0].chunk.id == results_upper[0].chunk.id
    
    def test_search_accent_insensitive(self, medical_chunks):
        """Test that search handles accents."""
        retriever = BM25Retriever(medical_chunks)
        results_accent = retriever.search("diabète", k=5)
        results_no_accent = retriever.search("diabete", k=5)
        
        # Should return same results with or without accents
        assert len(results_accent) == len(results_no_accent)
    
    def test_bm25_parameters(self, medical_chunks):
        """Test that k1 and b parameters affect scoring."""
        retriever_default = BM25Retriever(medical_chunks, k1=1.5, b=0.75)
        retriever_custom = BM25Retriever(medical_chunks, k1=2.0, b=0.5)
        
        results_default = retriever_default.search("diabète traitement", k=5)
        results_custom = retriever_custom.search("diabète traitement", k=5)
        
        # Different parameters should potentially give different scores
        # (though ranking might be similar for simple queries)
        assert len(results_default) > 0
        assert len(results_custom) > 0
    
    def test_retrieved_chunk_structure(self, medical_chunks):
        """Test that RetrievedChunk has correct structure."""
        retriever = BM25Retriever(medical_chunks)
        results = retriever.search("diabète", k=1)
        
        assert len(results) > 0
        result = results[0]
        
        # Check RetrievedChunk fields
        assert isinstance(result.chunk, Chunk)
        assert isinstance(result.score, float)
        assert isinstance(result.rank, int)
        assert result.rank == 1
        assert result.score > 0
        
        # Check Chunk fields
        assert result.chunk.id
        assert result.chunk.text
        assert result.chunk.source
        assert result.chunk.doc_title


class TestBM25Integration:
    """Integration tests for BM25."""
    
    def test_medical_qa_scenario(self, medical_chunks):
        """Test realistic medical QA scenario."""
        retriever = BM25Retriever(medical_chunks)
        
        # Question about diabetes treatment
        question = "Quel est le traitement du diabète de type 2?"
        results = retriever.search(question, k=3)
        
        assert len(results) > 0
        # Should find treatment-related chunks
        top_text = results[0].chunk.text.lower()
        assert "traitement" in top_text or "diabète" in top_text or "diabete" in top_text
    
    def test_cross_domain_query(self, medical_chunks):
        """Test that irrelevant chunks are not returned."""
        retriever = BM25Retriever(medical_chunks)
        
        # Query about neurology from cardio corpus
        results = retriever.search("accident vasculaire cérébral", k=5)
        
        # Should find AVC chunk
        assert len(results) > 0
        assert results[0].chunk.module == "neurologie"
    
    def test_stopword_handling(self, medical_chunks):
        """Test that queries with many stopwords still work."""
        retriever = BM25Retriever(medical_chunks)
        
        # Natural question with lots of stopwords
        query = "Qu'est-ce que le diabète de type 2 et comment le traiter?"
        results = retriever.search(query, k=3)
        
        # Should still find relevant chunks
        assert len(results) > 0
