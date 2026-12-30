"""Offline tests: retriever and LLM are fakes."""

import pytest

from src.common.schemas import Chunk, Question, RetrievedChunk
from src.generation.llm_client import LLMResponse
from src.generation.prompts import REFUSAL_TOKEN
from src.generation.rag_answer import (
    NO_LLM,
    REFUSAL_TEXT,
    RAGPipeline,
    drop_unknown_citations,
    merge_hits,
    parse_mcq_output,
)


def hit(cid, score=1.0, rank=1):
    return RetrievedChunk(
        chunk=Chunk(id=cid, text=f"text {cid}", source="wikipedia_fr", doc_title="Doc"),
        score=score,
        rank=rank,
    )


class FakeRetriever:
    def __init__(self, by_query=None, default=None):
        self.by_query = by_query or {}
        self.default = default if default is not None else [hit("a#0", 0.9), hit("b#1", 0.5, 2)]
        self.queries = []

    def search(self, query, k=10):
        self.queries.append(query)
        return self.by_query.get(query, self.default)[:k]


class FakeLLM:
    model = "fake"

    def __init__(self, text):
        self.text = text
        self.calls = []

    def generate(self, system, user, **kw):
        self.calls.append((system, user, kw))
        return LLMResponse(text=self.text, model="ollama:fake", latency_s=0.0)


def open_q(lang="fr"):
    return Question(id="q1", text="Traitement ?", lang=lang, type="open")


def mcq_q():
    return Question(
        id="m1",
        text="Le traitement ?",
        lang="fr",
        type="mcq",
        options={"A": "salbutamol", "B": "insuline", "C": "corticoïdes"},
    )


def run(text, question=None, **kw):
    llm = FakeLLM(text)
    retriever = kw.pop("retriever", FakeRetriever())
    return RAGPipeline(retriever, llm, **kw).answer(question or open_q()), llm


# --- open questions -----------------------------------------------------------
def test_grounded_answer_kept():
    r, _ = run("Le salbutamol traite la crise [a#0].")
    assert not r.answer.refused and r.refusal_reason is None
    assert r.answer.citations == ["a#0"] and r.answer.model == "ollama:fake"
    assert r.answer.question_id == "q1" and r.answer.latency_s >= 0


def test_answer_citing_only_unknown_ids_is_refused():
    r, _ = run("L'appendicectomie est le traitement [appendicite#1] [wiki:méningite#1].")
    assert r.answer.refused and r.refusal_reason == "no_valid_citation"
    assert r.answer.citations == [] and r.answer.text == REFUSAL_TEXT["fr"]
    assert "appendicectomie" in r.raw_output


def test_uncited_answer_kept_when_citations_not_required():
    r, _ = run("Réponse sans source.", require_citation=False)
    assert not r.answer.refused and r.answer.citations == []


def test_unknown_citations_removed_from_text():
    r, _ = run("Vrai [a#0]. Inventé [z#9].")
    assert r.answer.text == "Vrai [a#0]. Inventé." and r.answer.citations == ["a#0"]


def test_model_refusal_with_chatter_is_clean():
    r, _ = run(f"[a#0] ne parle pas de l'otite. {REFUSAL_TOKEN}", open_q("ar"))
    assert r.answer.refused and r.refusal_reason == "model_refused"
    assert r.answer.citations == [] and r.answer.text == REFUSAL_TEXT["ar"]


def test_no_hits_refuses_without_calling_llm():
    r, llm = run("ignored", retriever=FakeRetriever(default=[]))
    assert r.answer.refused and r.refusal_reason == "no_context"
    assert r.answer.model == NO_LLM and llm.calls == []


def test_low_score_gate():
    r, llm = run("ignored", min_score=0.95)
    assert r.refusal_reason == "low_score" and llm.calls == []
    r, llm = run("Ok [a#0].", min_score=0.8)
    assert not r.answer.refused and len(llm.calls) == 1


def test_prompt_receives_retrieved_passages():
    _, llm = run("Ok [a#0].")
    system, user, _ = llm.calls[0]
    assert "[a#0]" in user and "[b#1]" in user and REFUSAL_TOKEN in system


def test_record_has_evaluation_fields():
    r, _ = run("Ok [a#0].")
    rec = r.to_record()
    assert rec["retrieved_ids"] == ["a#0", "b#1"] and rec["refusal_reason"] is None
    assert rec["citations"] == ["a#0"]


# --- MCQ ----------------------------------------------------------------------
def test_mcq_selects_options_and_uses_json_mode():
    r, llm = run('{"answer": ["A", "C"], "justification": "Voir [a#0]."}', mcq_q())
    assert r.answer.selected_options == ["A", "C"] and r.answer.citations == ["a#0"]
    assert llm.calls[0][2]["json_mode"] is True


def test_mcq_refusal():
    r, _ = run(f'{{"answer": [], "justification": "{REFUSAL_TOKEN}"}}', mcq_q())
    assert r.answer.refused and r.answer.selected_options == []


def test_mcq_unparsable_is_refused():
    r, _ = run("Je pense que c'est A.", mcq_q())
    assert r.answer.refused and r.refusal_reason == "unparsable"


def test_mcq_retrieval_uses_stem_and_each_option():
    retriever = FakeRetriever(
        by_query={"Le traitement ? insuline": [hit("x#0", 0.99), hit("a#0", 0.95, 2)]}
    )
    r, _ = run('{"answer": ["B"], "justification": "x"}', mcq_q(), retriever=retriever, k=3)
    assert retriever.queries == [
        "Le traitement ?",
        "Le traitement ? salbutamol",
        "Le traitement ? insuline",
        "Le traitement ? corticoïdes",
    ]
    assert [h.chunk.id for h in r.hits] == ["x#0", "a#0", "b#1"]
    assert [h.rank for h in r.hits] == [1, 2, 3]


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"answer": ["a", "C. corticoïdes"], "justification": "j"}', (["A", "C"], "j")),
        ('{"answer": "A, C", "justification": "j"}', (["A", "C"], "j")),
        ('{"answer": ["E", "None"], "justification": "j"}', ([], "j")),
        ('Voici: {"answer": ["B"], "justification": "j"} fin', (["B"], "j")),
        ("pas de json", None),
    ],
)
def test_parse_mcq_output(text, expected):
    assert parse_mcq_output(text, {"A", "B", "C"}) == expected


# --- helpers ------------------------------------------------------------------
def test_merge_hits_keeps_best_score_per_chunk():
    merged = merge_hits([[hit("a#0", 0.2), hit("b#0", 0.5, 2)], [hit("a#0", 0.9)]], k=5)
    assert [(h.chunk.id, h.score, h.rank) for h in merged] == [("a#0", 0.9, 1), ("b#0", 0.5, 2)]


def test_drop_unknown_citations():
    assert drop_unknown_citations("A [x#1] et B [y#2].", {"y#2"}) == "A et B [y#2]."


# --- B0 -------------------------------------------------------------------------------
def test_b0_answers_without_passages():
    from src.generation.b0 import NoRetrievalBaseline

    llm = FakeLLM("La metformine.")
    r = NoRetrievalBaseline(llm).answer(open_q())
    assert not r.answer.refused and r.hits == [] and r.to_record()["retrieved_ids"] == []
    assert "CONTEXT" not in llm.calls[0][1]
    refused = NoRetrievalBaseline(FakeLLM(REFUSAL_TOKEN)).answer(open_q("en"))
    assert refused.answer.refused and refused.answer.text == REFUSAL_TEXT["en"]
    with pytest.raises(ValueError):
        NoRetrievalBaseline(llm).answer(mcq_q())
