"""MediQAl loader, MCQ systems and MCQ metrics (offline: fake LLM and retriever)."""

import json

import pytest

from src.common.schemas import Question
from src.eval.mcq_metrics import evaluate, hamming_score, score_item
from src.generation.prompts import mcq_no_context_prompt, mcq_prompt
from src.generation.rag_answer import RAGPipeline
from src.mcq.mcq_pipeline import MCQNoRetrievalBaseline, says_not_covered
from src.mcq.mediqal_loader import MCQItem, load_items, read_rows, sample, save_items, to_item
from tests.test_rag_answer import FakeLLM, FakeRetriever, hit


def row(**kw):
    base = {
        "id": 7,
        "clinical_case": "Homme de 60 ans, douleur thoracique.",
        "question": "Quel examen demander ?",
        "answer_a": "ECG",
        "answer_b": "Troponine",
        "answer_c": "IRM",
        "answer_d": "EEG",
        "answer_e": "",
        "correct_answers": "a, B",
        "medical_subject": "Cardiology",
        "question_type": "Reasoning",
    }
    return {**base, **kw}


def item(kind="mcqm", gold=("A", "B"), qid="m1", module="cardiologie"):
    q = Question(
        id=qid,
        text="?",
        lang="fr",
        type="mcq",
        options={k: k for k in "ABCD"},
        gold_options=list(gold),
        module=module,
    )
    return MCQItem(question=q, kind=kind, question_type="Reasoning", subject="Cardiology")


def record(selected, refused=False, text="ok", qid="m1"):
    return {"question_id": qid, "selected_options": selected, "refused": refused, "text": text}


# --- loader ---


def test_to_item_maps_subject_options_and_gold():
    it = to_item(row(), "mcqm", "dev")
    assert it.question.id == "mediqal-mcqm-7"
    assert it.question.module == "cardiologie"
    assert it.question.options == {"A": "ECG", "B": "Troponine", "C": "IRM", "D": "EEG"}
    assert it.question.gold_options == ["A", "B"]
    assert it.question.text.startswith("Homme de 60 ans") and "Quel examen" in it.question.text


def test_to_item_skips_other_subjects_and_bad_keys():
    assert to_item(row(medical_subject="Dermatology"), "mcqu", "dev") is None
    assert to_item(row(correct_answers="E"), "mcqu", "dev") is None  # empty option E
    assert to_item(row(correct_answers=""), "mcqu", "dev") is None


def test_to_item_without_case():
    assert to_item(row(clinical_case=None), "mcqu", "dev").question.text == "Quel examen demander ?"


def test_sample_is_deterministic_and_per_module_kind():
    items = [to_item(row(id=i), k, "dev") for i in range(20) for k in ("mcqu", "mcqm")]
    picked = sample(items, 3)
    assert len(picked) == 6
    assert [i.question.id for i in picked] == [i.question.id for i in sample(reversed(items), 3)]


def test_read_rows_json_and_jsonl(tmp_path):
    rows = [row(id=1), row(id=2)]
    (tmp_path / "a.json").write_text(json.dumps(rows), encoding="utf-8")
    (tmp_path / "b.json").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert read_rows(tmp_path / "a.json") == rows == read_rows(tmp_path / "b.json")


def test_save_and_load_items(tmp_path):
    items = [item("mcqu", ("A",), "u1"), item("mcqm", ("A", "B"), "m1")]
    path = tmp_path / "dev.jsonl"
    assert save_items(items, path) == 2
    assert [i.question.id for i in load_items(path, "mcqm")] == ["m1"]
    assert load_items(path) == items


# --- prompts ---


def test_mcq_prompt_modes_and_single_hint():
    _, user = mcq_prompt("Q ?", {"A": "x", "B": "y"}, [hit("a#0")], "fr", single=True)
    assert "Exactly one option is correct." in user
    may, _ = mcq_prompt("Q ?", {"A": "x"}, [hit("a#0")], "fr")
    forced, _ = mcq_prompt("Q ?", {"A": "x"}, [hit("a#0")], "fr", allow_refusal=False)
    assert "[NO_ANSWER]" in may and "[NO_ANSWER]" not in forced
    assert "Not covered by the CONTEXT" in forced


def test_mcq_no_context_prompt_has_no_context():
    system, user = mcq_no_context_prompt("Q ?", {"A": "x"}, "fr")
    assert "CONTEXT" not in system + user and "A" in user


# --- systems ---


def test_rag_forced_keeps_a_not_covered_choice():
    out = json.dumps({"answer": ["B"], "justification": "Not covered by the CONTEXT: guess."})
    pipe = RAGPipeline(FakeRetriever(), FakeLLM(out), mcq_allow_refusal=False)
    a = pipe.answer(item().question, single=True).answer
    assert a.selected_options == ["B"] and not a.refused
    assert says_not_covered(a.text)
    assert "Exactly one option is correct." in pipe.llm.calls[0][1]


def test_rag_may_refuse_abstains():
    out = json.dumps({"answer": [], "justification": "[NO_ANSWER]"})
    a = RAGPipeline(FakeRetriever(), FakeLLM(out)).answer(item().question).answer
    assert a.refused


def test_b0_mcq_answers_without_passages():
    llm = FakeLLM(json.dumps({"answer": ["a", "C"], "justification": "parce que"}))
    result = MCQNoRetrievalBaseline(llm).answer(item().question)
    assert result.answer.selected_options == ["A", "C"] and result.hits == []
    assert llm.calls[0][2]["json_mode"] is True


@pytest.mark.parametrize("text", ["pas du JSON", json.dumps({"answer": []})])
def test_b0_mcq_unparsable_or_empty_is_abstention(text):
    result = MCQNoRetrievalBaseline(FakeLLM(text)).answer(item().question)
    assert result.answer.refused


def test_b0_mcq_rejects_open_questions():
    with pytest.raises(ValueError):
        MCQNoRetrievalBaseline(FakeLLM("")).answer(
            Question(id="o", text="?", lang="fr", type="open")
        )


# --- metrics ---


def test_hamming_score():
    assert hamming_score({"A", "B"}, {"A", "B"}) == 1.0
    assert hamming_score({"A"}, {"A", "B"}) == 0.5
    assert hamming_score({"A", "C"}, {"A", "B"}) == pytest.approx(1 / 3)
    assert hamming_score({"C"}, {"A"}) == 0.0


def test_score_item_exact_partial_and_refusal():
    assert score_item(record(["A", "B"]), item()).exact == 1.0
    partial = score_item(record(["A"]), item())
    assert partial.exact == 0.0 and partial.hamming == 0.5
    refused = score_item(record(["A"], refused=True), item())
    assert refused.exact == refused.hamming == 0.0 and refused.predicted == ""
    assert score_item(record(["A"], text="Not covered by the CONTEXT: x"), item()).not_covered


def test_evaluate_breakdowns_and_missing():
    items = [item("mcqu", ("A",), "u1"), item("mcqm", ("A", "B"), "m1"), item(qid="m2")]
    records = [record(["A"], qid="u1"), record([], refused=True, qid="m1")]
    report = evaluate(records, items)
    assert report["overall"]["n"] == 2
    assert report["overall"]["exact"] == 0.5
    assert report["overall"]["abstention_rate"] == 0.5
    assert report["overall"]["exact_answered"] == 1.0
    assert report["by_kind"]["mcqu"]["exact"] == 1.0
    assert report["by_kind"]["mcqm"]["exact"] == 0.0
    assert "mcqm/cardiologie" in report["by_kind_module"]
    assert report["missing_answers"] == ["m2"]
