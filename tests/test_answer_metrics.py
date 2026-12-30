import pytest

from src.common.schemas import Chunk, Question
from src.eval.answer_metrics import (
    aggregate,
    content_words,
    evaluate,
    extract_numbers,
    normalize,
    overlap,
    score_answer,
)

CHUNKS = {
    "wiki:Thrombopénie#0": Chunk(
        id="wiki:Thrombopénie#0",
        text="On parle de thrombopénie en dessous de 150 000 plaquettes/mm³ (150 G/L).",
        source="wikipedia_fr",
        doc_title="Thrombopénie",
    ),
    "wiki:Asthme#2": Chunk(
        id="wiki:Asthme#2",
        text="Le salbutamol inhalé traite la crise d'asthme.",
        source="wikipedia_fr",
        doc_title="Asthme",
    ),
}


def question(lang="fr", answerable=True, gold="Moins de 150 G/L."):
    return Question(
        id=f"HEM09-{lang}",
        text="?",
        lang=lang,
        type="open",
        module="hematologie",
        answerable=answerable,
        gold_answer=gold if answerable else None,
        gold_chunk_ids=["wiki:Thrombopénie#0"] if answerable else [],
    )


def record(text, refused=False, citations=(), retrieved=("wiki:Thrombopénie#0",), qid=None):
    return {
        "question_id": qid or "HEM09-fr",
        "text": text,
        "refused": refused,
        "citations": list(citations),
        "retrieved_ids": list(retrieved),
    }


# --- normalisation ---------------------------------------------------------------
def test_normalize_arabic_variants_and_diacritics():
    assert normalize("أَنِيمِيَا إبرة آلام مستشفى") == normalize("انيميا ابره الام مستشفي")


def test_content_words_drop_stopwords_citations_and_arabic_article():
    assert content_words("Le salbutamol [wiki:Asthme#2] traite l'asthme.") == [
        "salbutamol",
        "traite",
        "asthme",
    ]
    assert content_words("والكبد") == ["كبد"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("7,5 mmol et 7.50", ["7.5", "7.5"]),
        ("150 000/mm³ soit 150 G/L", ["150000", "150"]),
        ("٧٫٥ و ١٥٠", ["7.5", "150"]),
        ("Voir [wiki:Diabète_de_type_2#3], 80 %", ["80"]),
        ("7-9 % des cas", ["7", "9"]),
    ],
)
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


def test_overlap_counts_gold_words_found():
    f1, recall = overlap("Moins de 150 G/L de plaquettes.", "Moins de 150 G/L.")
    assert recall == 1.0 and 0 < f1 < 1  # "plaquettes" is extra
    assert overlap("Sous 100 G/L.", "Moins de 150 G/L.") == (0.0, 0.0)  # wrong threshold
    assert overlap("rien à voir", "Moins de 150 G/L.") == (0.0, 0.0)


# --- per-answer ------------------------------------------------------------------
def test_grounded_answer():
    s = score_answer(
        record(
            "En dessous de 150 000 plaquettes [wiki:Thrombopénie#0].",
            citations=["wiki:Thrombopénie#0"],
        ),
        question(),
        CHUNKS,
    )
    assert s.refusal_correct and s.cited and s.citation_hit
    assert s.numbers_total == 1 and s.numeric_fidelity == 1.0
    assert s.faithfulness == 1.0


def test_wrong_number_lowers_numeric_fidelity():
    s = score_answer(
        record("Sous 100 G/L ou 150 G/L.", citations=["wiki:Thrombopénie#0"]), question(), CHUNKS
    )
    assert (s.numbers_total, s.numbers_supported) == (2, 1)


def test_without_citations_support_is_the_retrieved_chunks():
    s = score_answer(record("Sous 150 G/L."), question(), CHUNKS)
    assert not s.cited and s.citation_hit is False and s.numeric_fidelity == 1.0


def test_wrong_citation_is_not_a_hit():
    s = score_answer(
        record("Salbutamol [wiki:Asthme#2].", citations=["wiki:Asthme#2"]), question(), CHUNKS
    )
    assert s.citation_hit is False and s.faithfulness == 1.0


def test_cross_lingual_answer_has_no_lexical_faithfulness():
    q = question(lang="ar", gold="أقل من 150")
    s = score_answer(
        record("أقل من ١٥٠ [wiki:Thrombopénie#0]", citations=["wiki:Thrombopénie#0"], qid=q.id),
        q,
        CHUNKS,
    )
    assert s.faithfulness is None and s.numeric_fidelity == 1.0 and s.gold_recall == 1.0


def test_refusals():
    good = score_answer(record("Refus", refused=True), question(answerable=False), CHUNKS)
    bad = score_answer(record("Refus", refused=True), question(), CHUNKS)
    missed = score_answer(record("Une dose inventée de 5 mg."), question(answerable=False), CHUNKS)
    assert good.refusal_correct and good.f1 is None
    assert not bad.refusal_correct and bad.f1 == 0.0 and bad.citation_hit is None
    assert not missed.refusal_correct and missed.numbers_supported == 0


def test_b0_record_without_passages():
    s = score_answer(record("Moins de 150 G/L.", retrieved=()), question(), CHUNKS)
    assert s.faithfulness is None and s.numeric_fidelity is None and s.gold_recall == 1.0


# --- aggregation -----------------------------------------------------------------
def test_aggregate_rates():
    scores = [
        score_answer(record("Refus", refused=True), question(answerable=False), CHUNKS),
        score_answer(record("Inventé 5 mg."), question(answerable=False), CHUNKS),
        score_answer(record("Refus", refused=True), question(), CHUNKS),
        score_answer(
            record("150 G/L [wiki:Thrombopénie#0]", citations=["wiki:Thrombopénie#0"]),
            question(),
            CHUNKS,
        ),
    ]
    agg = aggregate(scores)
    assert agg["n"] == 4 and agg["refusal_accuracy"] == 0.5
    assert agg["correct_refusal_rate"] == 0.5 and agg["false_refusal_rate"] == 0.5
    assert agg["citation_hit"] == 1.0  # refused answerable questions are excluded
    assert agg["numeric_fidelity"] == round(1 / 2, 4) and agg["n_numbers"] == 2


def test_evaluate_groups_and_rejects_unknown_ids():
    qs = [question(), question(lang="en", gold="Below 150 G/L.")]
    report = evaluate(
        [record("150 G/L"), record("Below 150 G/L", qid="HEM09-en")], qs, list(CHUNKS.values())
    )
    assert set(report["by_lang"]) == {"fr", "en"} and report["missing_answers"] == []
    assert "refusal_accuracy_ci_low" in report["overall"]
    with pytest.raises(ValueError):
        evaluate([record("x", qid="nope")], qs, list(CHUNKS.values()))


def test_lang_match():
    q_en = question(lang="en", gold="Below 150 G/L.")
    english = score_answer(
        record("Below 150 G/L [wiki:Thrombopénie#0].", qid=q_en.id), q_en, CHUNKS
    )
    french = score_answer(
        record("L'emicizumab est administré en injection sous-cutanée.", qid=q_en.id), q_en, CHUNKS
    )
    refused = score_answer(record("Refus", refused=True, qid=q_en.id), q_en, CHUNKS)
    assert english.lang_match is True and french.lang_match is False
    assert refused.lang_match is None
    assert aggregate([english, french, refused])["lang_match"] == 0.5
