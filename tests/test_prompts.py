import pytest

from src.common.schemas import Chunk, RetrievedChunk
from src.generation.prompts import (
    REFUSAL_TOKEN,
    extract_citations,
    is_refusal,
    mcq_prompt,
    open_prompt,
)

RC = [
    RetrievedChunk(
        chunk=Chunk(
            id="wiki:Asthme#2", text="Le salbutamol...", source="wikipedia_fr", doc_title="Asthme"
        ),
        score=1.0,
        rank=1,
    )
]


def test_open_prompt_contains_ids_and_lang():
    system, user = open_prompt("Traitement ?", RC, "ar")
    assert "[wiki:Asthme#2]" in user and "Arabic" in system and REFUSAL_TOKEN in system


def test_mcq_prompt_has_json_and_sorted_options():
    system, user = mcq_prompt("Q", {"B": "b", "A": "a"}, RC, "fr")
    assert '{"answer": ["A", "C"]' in system
    assert user.index("A. a") < user.index("B. b")


def test_extract_citations_filters_and_dedups():
    t = "X [wiki:Asthme#2]. Y [wiki:Asthme#2] [fake#9]."
    assert extract_citations(t, {"wiki:Asthme#2"}) == ["wiki:Asthme#2"]
    assert extract_citations(t) == ["wiki:Asthme#2", "fake#9"]


def test_refusal():
    assert is_refusal(REFUSAL_TOKEN) and is_refusal("  ") and not is_refusal("ok")


@pytest.mark.parametrize(
    "text",
    [
        "لا يوجد ذكر لجرعة التحميل لسترات الكافيين في انقطاع التنفس عند الخديج في النص.",
        "[wiki:Tétanos#27] لا يوجد في هذا السياق أي معلومات عن التواء الحبل المنوي.",
        "في تونس، لا يوجد رقم هاتف الإسعاف في هذا النص، ولكن في النص السابق يوجد 15.",
        "[wiki:Déficit_en_glucose-6-phosphate_déshydrogénase#6]",
        "Le contexte ne mentionne pas la dose de charge de l'émicizumab.",
        "Aucune information sur ce point dans les passages fournis.",
        "The provided context does not mention the loading dose.",
        "There is no information about this in the passages.",
    ],
)
def test_refusal_in_words(text):
    assert is_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        "La metformine est le traitement de première intention [wiki:Diabète#3].",
        "La drépanocytose n'est pas contagieuse ; elle se transmet sur le mode récessif [wiki:D#1].",
        "Il n'y a pas de traitement curatif : la prise en charge est symptomatique [wiki:P#2].",
        "Penicillin is not effective against viruses [wiki:A#1].",
        "لا يُنصح بالأسبرين عند الأطفال بسبب متلازمة راي [wiki:Aspirine#4].",
        "Le diagnostic repose sur le test de la sueur. Le texte ne précise pas le seuil [wiki:M#1].",
    ],
)
def test_real_answers_are_not_refusals(text):
    assert not is_refusal(text)


def test_language_reminder_comes_last():
    _, user = open_prompt("Which test?", RC, "en")
    assert user.rstrip().endswith("even if the CONTEXT is not.") and "in English" in user
    _, user = mcq_prompt("Q", {"A": "a"}, RC, "ar")
    assert (
        user.rstrip().endswith("even if the CONTEXT is not.") and "justification in Arabic" in user
    )
