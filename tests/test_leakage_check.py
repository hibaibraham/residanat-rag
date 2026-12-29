"""Offline tests for eval-to-corpus leakage detection."""

from src.common.schemas import Chunk, Question
from src.eval.leakage_check import check_leakage


def test_leakage_detects_exact_and_ngram_overlap_and_clears_clean_questions():
    chunks = [
        Chunk(
            id="wiki:Diabète#1",
            text=(
                "La metformine est le traitement pharmacologique de première intention "
                "du diabète de type 2 en l'absence de contre-indication rénale sévère."
            ),
            source="wikipedia_fr",
            doc_title="Diabète de type 2",
        ),
        Chunk(
            id="wiki:Asthme#1",
            text="Le salbutamol est utilisé en cas de crise d'asthme aiguë.",
            source="wikipedia_fr",
            doc_title="Asthme",
        ),
    ]
    questions = [
        Question(
            id="q_exact",
            text="La metformine est le traitement pharmacologique de première intention",
            lang="fr",
            type="open",
        ),
        Question(
            id="q_ngram",
            text=(
                "Selon les cours, la metformine est le traitement pharmacologique "
                "de première intention du diabète de type 2."
            ),
            lang="fr",
            type="open",
        ),
        Question(
            id="q_clean",
            text="Quelles sont les complications microvasculaires tardives de la rétinopathie ?",
            lang="fr",
            type="open",
        ),
    ]

    report = check_leakage(
        questions, chunks, ngram_size=6, ngram_threshold=0.4, tfidf_threshold=0.8
    )
    assert report["total_questions"] == 3
    assert report["flagged_questions"] == 2
    assert report["leakage_rate"] == round(2 / 3, 6)

    methods = {pair["question_id"]: pair["method"] for pair in report["flagged_pairs"]}
    assert methods["q_exact"] == "exact_substring"
    assert methods["q_ngram"] == "ngram_overlap"
    assert "q_clean" not in methods
