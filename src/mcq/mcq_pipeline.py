"""MCQ systems: the B0 baseline (LLM alone) and a builder for the RAG pipeline in MCQ mode.

Both return the shared ``RAGResult``, so ``src.eval.mcq_metrics`` scores them the same way.
"""

from __future__ import annotations

import time

from src.common.schemas import Answer, Question
from src.generation.prompts import mcq_no_context_prompt
from src.generation.rag_answer import LLM, RAGResult, parse_mcq_output, refuse

NOT_COVERED = "Not covered by the CONTEXT"


class MCQNoRetrievalBaseline:
    """B0 for MCQ: same question, options and JSON format, no passages."""

    def __init__(self, llm: LLM, max_tokens: int = 512):
        self.llm = llm
        self.max_tokens = max_tokens

    def answer(self, question: Question, single: bool | None = None) -> RAGResult:
        if question.type != "mcq":
            raise ValueError("MCQNoRetrievalBaseline handles MCQ only")
        t0 = time.perf_counter()
        system, user = mcq_no_context_prompt(
            question.text, question.options, question.lang, single=single
        )
        resp = self.llm.generate(system, user, max_tokens=self.max_tokens, json_mode=True)
        result = postprocess_mcq_b0(question, resp.text, resp.model)
        result.answer.latency_s = time.perf_counter() - t0
        return result


def postprocess_mcq_b0(question: Question, raw: str, model: str) -> RAGResult:
    parsed = parse_mcq_output(raw, set(question.options))
    if parsed is None:
        return refuse(question, [], "unparsable", model, raw)
    selected, justification = parsed
    if not selected:
        return refuse(question, [], "model_refused", model, raw)
    answer = Answer(
        question_id=question.id, text=justification, selected_options=selected, model=model
    )
    return RAGResult(answer, [], raw)


def says_not_covered(text: str) -> bool:
    """Forced RAG mode: the model chose but flagged that the passages did not cover the MCQ."""
    return NOT_COVERED.lower() in text[:80].lower()
