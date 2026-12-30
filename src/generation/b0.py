"""Baseline B0: the LLM answers alone, without retrieval (what a generic chatbot gives).

It returns the same ``RAGResult`` as ``RAGPipeline``, so both are scored by the same code.
"""

from __future__ import annotations

import time

from src.common.schemas import Answer, Question
from src.generation.prompts import is_refusal, no_context_prompt
from src.generation.rag_answer import LLM, REFUSAL_TEXT, RAGResult


class NoRetrievalBaseline:
    def __init__(self, llm: LLM, max_tokens: int = 512):
        self.llm = llm
        self.max_tokens = max_tokens

    def answer(self, question: Question) -> RAGResult:
        if question.type != "open":
            raise ValueError("B0 handles open questions; MCQ baselines live in src/mcq")
        t0 = time.perf_counter()
        resp = self.llm.generate(
            *no_context_prompt(question.text, question.lang), max_tokens=self.max_tokens
        )
        refused = is_refusal(resp.text)
        answer = Answer(
            question_id=question.id,
            text=REFUSAL_TEXT[question.lang] if refused else resp.text,
            refused=refused,
            model=resp.model,
            latency_s=time.perf_counter() - t0,
        )
        return RAGResult(answer, [], resp.text, "model_refused" if refused else None)
