"""Offline tests: the neural models are replaced by small fakes."""

import numpy as np
import pytest

from src.common.schemas import Chunk, RetrievedChunk
from src.retrieval.bm25 import BM25Retriever, tokenize
from src.retrieval.corpus import load_chunks
from src.retrieval.dense import DenseRetriever
from src.retrieval.factory import build_retriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import RerankedRetriever


def chunk(cid, text, title="Doc"):
    return Chunk(id=cid, text=text, source="wikipedia_fr", doc_title=title)


CHUNKS = [
    chunk("asthme#0", "Le salbutamol inhalé traite la crise.", "Asthme"),
    chunk("diabete#0", "La metformine est le traitement de première intention.", "Diabète"),
    chunk("hta#0", "Les inhibiteurs calciques abaissent la pression artérielle.", "Hypertension"),
]


class FakeEncoder:
    """Bag-of-words over a tiny vocabulary; records what it was given."""

    VOCAB = ["salbutamol", "metformine", "pression"]

    def __init__(self):
        self.calls = []

    def encode(self, sentences, **kwargs):
        self.calls.append(list(sentences))
        v = np.array([[float(w in s.lower()) for w in self.VOCAB] for s in sentences])
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class FixedRetriever:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=10):
        return [
            RetrievedChunk(chunk=chunk(c, c), score=0.0, rank=r)
            for r, c in enumerate(self.ids[:k], start=1)
        ]


def ids(hits):
    return [h.chunk.id for h in hits]


def test_tokenize_french():
    assert tokenize("L'hypertension artérielle à 7,5 mmol") == [
        "hypertension",
        "arterielle",
        "7,5",
        "mmol",
    ]


def test_tokenize_keeps_arabic_words_whole():
    assert tokenize("مَرَض أعراض") == ["مَرَض", "أعراض"]


def test_bm25_ignores_accents_and_uses_title():
    r = BM25Retriever(CHUNKS)
    assert ids(r.search("premiere intention"))[0] == "diabete#0"
    assert ids(r.search("asthme")) == ["asthme#0"]


def test_bm25_returns_nothing_without_shared_term():
    assert BM25Retriever(CHUNKS).search("ما هو علاج الربو؟") == []
    assert BM25Retriever([]).search("asthme") == []


def test_bm25_prefers_rare_terms():
    docs = [chunk("a", "fievre toux"), chunk("b", "fievre purpura"), chunk("c", "fievre")]
    assert ids(BM25Retriever(docs).search("fievre purpura"))[0] == "b"


def test_dense_uses_e5_prefixes_and_ranks():
    enc = FakeEncoder()
    r = DenseRetriever(CHUNKS, "intfloat/multilingual-e5-small", index_dir=None, encoder=enc)
    hits = r.search("metformine", k=2)
    assert ids(hits)[0] == "diabete#0" and [h.rank for h in hits] == [1, 2]
    assert enc.calls[0][0].startswith("passage: ") and enc.calls[1] == ["query: metformine"]


def test_dense_cache_reused_only_for_same_chunks(tmp_path):
    def build(chunks):
        enc = FakeEncoder()
        DenseRetriever(chunks, "e5", index_dir=tmp_path, encoder=enc)
        return len(enc.calls)

    assert build(CHUNKS) == 1
    assert build(CHUNKS) == 0
    assert build([chunk("asthme#0", "texte modifié")] + CHUNKS[1:]) == 1


def test_rrf_rewards_agreement():
    hits = HybridRetriever([FixedRetriever(["a", "b"]), FixedRetriever(["c", "b"])]).search("q")
    assert ids(hits) == ["b", "a", "c"]
    assert hits[0].score == pytest.approx(2 / 62)


def test_reranker_reorders_and_truncates():
    class Scorer:
        def predict(self, pairs, **kwargs):
            return [1.0 if "c" in text.split("\n")[1] else 0.0 for _, text in pairs]

    r = RerankedRetriever(FixedRetriever(["a", "b", "c"]), scorer=Scorer())
    hits = r.search("q", k=2)
    assert ids(hits) == ["c", "a"] and [h.rank for h in hits] == [1, 2]


def test_load_chunks_rejects_duplicates(tmp_path):
    p = tmp_path / "chunks.jsonl"
    line = CHUNKS[0].model_dump_json() + "\n"
    p.write_text(line, encoding="utf-8")
    assert load_chunks(p) == [CHUNKS[0]]
    p.write_text(line * 2, encoding="utf-8")
    with pytest.raises(ValueError):
        load_chunks(p)


def test_factory_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_retriever("nope", CHUNKS)
