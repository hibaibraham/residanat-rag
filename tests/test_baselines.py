"""Offline tests for baselines B1 (BM25) and B2 (dense)."""

import numpy as np

from baselines.b1_bm25 import run_b1_bm25
from baselines.b2_dense import run_b2_dense
from src.common.schemas import Chunk, Question

CHUNKS = [
    Chunk(
        id="wiki:Asthme#1",
        text="Le salbutamol est le bronchodilatateur de secours dans la crise d'asthme.",
        source="wikipedia_fr",
        doc_title="Asthme",
        module="pneumologie",
    ),
    Chunk(
        id="wiki:Diabète#1",
        text="La metformine est prescrite en première intention dans le diabète de type 2.",
        source="wikipedia_fr",
        doc_title="Diabète de type 2",
        module="endocrinologie",
    ),
]

QUESTIONS = [
    Question(
        id="q1",
        text="Quel bronchodilatateur utiliser pour une crise d'asthme ?",
        lang="fr",
        type="open",
        gold_chunk_ids=["wiki:Asthme#1"],
        module="pneumologie",
    ),
    Question(
        id="q2",
        text="Traitement par metformine du diabète",
        lang="fr",
        type="open",
        gold_chunk_ids=["wiki:Diabète#1"],
        module="endocrinologie",
    ),
]


class FakeEncoder:
    VOCAB = ("asthme", "salbutamol", "diabete", "metformine")

    def encode(self, sentences, **kwargs):
        rows = []
        for s in sentences:
            low = s.lower().replace("è", "e")
            vec = np.array([low.count(term) for term in self.VOCAB], dtype=np.float32)
            norm = np.linalg.norm(vec)
            rows.append(vec / norm if norm > 0 else vec)
        return np.vstack(rows)


def test_b1_bm25_baseline_runs_and_scores():
    report = run_b1_bm25(CHUNKS, QUESTIONS, k_values=(1, 2))
    assert report["baseline"] == "b1_bm25"
    assert report["overall"]["n_questions"] == 2.0
    assert report["overall"]["recall@1"] == 1.0
    assert report["overall"]["mrr"] == 1.0


def test_b2_dense_baseline_runs_and_scores():
    report = run_b2_dense(
        CHUNKS,
        QUESTIONS,
        k_values=(1, 2),
        index_dir=None,
        encoder=FakeEncoder(),
    )
    assert report["baseline"] == "b2_dense"
    assert report["overall"]["n_questions"] == 2.0
    assert report["overall"]["recall@1"] == 1.0
    assert report["overall"]["mrr"] == 1.0
