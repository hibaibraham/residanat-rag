"""Grounded answering: question -> retrieval -> prompt -> LLM -> Answer.

An answer is refused, in this order, when:
1. nothing is retrieved, or the best score is below ``min_score``: the LLM is not called;
2. the model returns the refusal token;
3. an open answer cites no passage of its CONTEXT (``require_citation``). Citations are the
   only evidence that the answer comes from the sources, so an uncited answer is not trusted.

MCQ answers are scored on the chosen options, so their citations are reported, not enforced.

Command line:
    python -m src.generation.rag_answer --chunks data/processed/chunks.jsonl -q "Question ?"
    python -m src.generation.rag_answer --chunks ... --questions q.jsonl --output answers.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, get_args

from src.common.schemas import Answer, Question, RetrievedChunk, Retriever
from src.generation.llm_client import LLMResponse
from src.generation.prompts import (
    CITATION_RE,
    extract_citations,
    is_refusal,
    mcq_prompt,
    open_prompt,
)

RefusalReason = Literal[
    "no_context", "low_score", "model_refused", "no_valid_citation", "unparsable"
]

REFUSAL_TEXT = {
    "fr": "Les sources disponibles ne permettent pas de répondre à cette question.",
    "en": "The available sources do not allow answering this question.",
    "ar": "لا تسمح المصادر المتاحة بالإجابة عن هذا السؤال.",
    "darija": "لا تسمح المصادر المتاحة بالإجابة عن هذا السؤال.",
}
NO_LLM = "none"  # Answer.model when the retrieval gate refused before calling the LLM


class LLM(Protocol):
    model: str

    def generate(self, system: str, user: str, **kw) -> LLMResponse: ...


@dataclass
class RAGResult:
    answer: Answer
    hits: list[RetrievedChunk]  # passages given to the model (diagnostic mode)
    raw_output: str = ""  # model output before post-processing
    refusal_reason: RefusalReason | None = None

    def to_record(self) -> dict:
        """One JSONL line: the Answer fields plus what the evaluation needs."""
        return {
            **self.answer.model_dump(),
            "retrieved_ids": [h.chunk.id for h in self.hits],
            "refusal_reason": self.refusal_reason,
            "raw_output": self.raw_output,
        }


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        k: int = 5,
        min_score: float | None = None,
        require_citation: bool = True,
        max_tokens: int = 512,
        mcq_allow_refusal: bool = True,
    ):
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.min_score = min_score  # depends on the retriever's scale: tune on the dev split
        self.require_citation = require_citation
        self.max_tokens = max_tokens
        # False: the model must still pick an option when the passages do not cover the MCQ
        self.mcq_allow_refusal = mcq_allow_refusal

    def retrieve(self, question: Question) -> list[RetrievedChunk]:
        """MCQ: the stem and stem + each option are all used as queries."""
        if question.type == "mcq" and question.options:
            queries = [question.text] + [
                f"{question.text} {text}" for _, text in sorted(question.options.items())
            ]
            return merge_hits([self.retriever.search(q, self.k) for q in queries], self.k)
        return self.retriever.search(question.text, self.k)

    def answer(self, question: Question, single: bool | None = None) -> RAGResult:
        """``single``: the MCQ states that exactly one option is correct."""
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        if not hits:
            result = refuse(question, hits, "no_context", NO_LLM)
        elif self.min_score is not None and max(h.score for h in hits) < self.min_score:
            result = refuse(question, hits, "low_score", NO_LLM)
        elif question.type == "mcq":
            result = self._answer_mcq(question, hits, single)
        else:
            result = self._answer_open(question, hits)
        result.answer.latency_s = time.perf_counter() - t0
        return result

    def _answer_open(self, q: Question, hits: list[RetrievedChunk]) -> RAGResult:
        resp = self.llm.generate(*open_prompt(q.text, hits, q.lang), max_tokens=self.max_tokens)
        return postprocess_open(q, hits, resp.text, resp.model, self.require_citation)

    def _answer_mcq(
        self, q: Question, hits: list[RetrievedChunk], single: bool | None = None
    ) -> RAGResult:
        system, user = mcq_prompt(
            q.text, q.options, hits, q.lang, single=single, allow_refusal=self.mcq_allow_refusal
        )
        resp = self.llm.generate(system, user, max_tokens=self.max_tokens, json_mode=True)
        parsed = parse_mcq_output(resp.text, set(q.options))
        if parsed is None:
            return refuse(q, hits, "unparsable", resp.model, resp.text)
        selected, justification = parsed
        # In forced mode a justification saying "Not covered" still comes with a choice.
        if not selected or (self.mcq_allow_refusal and is_refusal(justification)):
            return refuse(q, hits, "model_refused", resp.model, resp.text)
        allowed = {h.chunk.id for h in hits}
        answer = Answer(
            question_id=q.id,
            text=drop_unknown_citations(justification, allowed),
            selected_options=selected,
            citations=extract_citations(justification, allowed),
            model=resp.model,
        )
        return RAGResult(answer, hits, resp.text)


def refuse(
    q: Question, hits: list[RetrievedChunk], reason: RefusalReason, model: str, raw: str = ""
) -> RAGResult:
    answer = Answer(question_id=q.id, text=REFUSAL_TEXT[q.lang], refused=True, model=model)
    return RAGResult(answer, hits, raw, reason)


def postprocess_open(
    q: Question, hits: list[RetrievedChunk], raw: str, model: str, require_citation: bool = True
) -> RAGResult:
    """Model output -> Answer. Separate from the LLM call, so saved raw outputs can be
    post-processed again when these rules change, without generating anew."""
    if is_refusal(raw):
        return refuse(q, hits, "model_refused", model, raw)
    allowed = {h.chunk.id for h in hits}
    citations = extract_citations(raw, allowed)
    if require_citation and not citations:
        return refuse(q, hits, "no_valid_citation", model, raw)
    answer = Answer(
        question_id=q.id,
        text=drop_unknown_citations(raw, allowed),
        citations=citations,
        model=model,
    )
    return RAGResult(answer, hits, raw)


def merge_hits(result_lists: list[list[RetrievedChunk]], k: int) -> list[RetrievedChunk]:
    """Union of several result lists from the same retriever, best score per chunk."""
    best: dict[str, RetrievedChunk] = {}
    for hits in result_lists:
        for h in hits:
            if h.chunk.id not in best or h.score > best[h.chunk.id].score:
                best[h.chunk.id] = h
    top = sorted(best.values(), key=lambda h: -h.score)[:k]  # stable: ties keep first seen
    return [
        RetrievedChunk(chunk=h.chunk, score=h.score, rank=r) for r, h in enumerate(top, start=1)
    ]


def drop_unknown_citations(text: str, allowed: set[str]) -> str:
    """Remove citations of passages the model was not shown (invented or misspelt ids)."""

    def keep(m: re.Match) -> str:
        return m.group(0) if m.group(1) in allowed else ""

    return re.sub(r" ?" + CITATION_RE.pattern, keep, text).strip()


def parse_mcq_output(text: str, options: set[str]) -> tuple[list[str], str] | None:
    """Read {"answer": [...], "justification": "..."}; None if no JSON object is found."""
    data = None
    for candidate in (text, *re.findall(r"\{.*\}", text, flags=re.S)):
        try:
            data = json.loads(candidate)
            break
        except ValueError:
            continue
    if not isinstance(data, dict):
        return None
    raw = data.get("answer", [])
    items = raw if isinstance(raw, list) else re.split(r"[\s,;/]+", str(raw))
    by_upper = {o.upper(): o for o in options}
    selected = set()
    for item in items:
        # Accepts "A", "a", "A. Metformine"; whole words such as "None" are ignored.
        m = re.match(r"\s*([A-Za-z])(?![A-Za-z])", str(item))
        if m and m.group(1).upper() in by_upper:
            selected.add(by_upper[m.group(1).upper()])
    return sorted(selected), str(data.get("justification", ""))


def main() -> None:
    from src.generation.llm_client import LLMClient, LLMError
    from src.retrieval.corpus import load_chunks
    from src.retrieval.factory import RetrieverName, build_retriever

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--config", choices=get_args(RetrieverName), default="hybrid_rerank")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-q", "--question", help="One open question")
    source.add_argument("--questions", type=Path, help="Questions JSONL")
    parser.add_argument("--lang", default="fr", choices=list(REFUSAL_TEXT))
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--output", type=Path, help="Answers JSONL (with --questions)")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--model", help="Ollama model (default: LLM_MODEL)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

    llm = LLMClient(model=args.model) if args.model else LLMClient()
    pipeline = RAGPipeline(
        build_retriever(args.config, load_chunks(args.chunks)),
        llm,
        k=args.k,
        min_score=args.min_score,
    )

    if args.question:
        r = pipeline.answer(Question(id="cli", text=args.question, lang=args.lang, type="open"))
        for h in r.hits:
            print(f"  {h.rank}. {h.score:.3f} [{h.chunk.id}] {h.chunk.text[:100]!r}")
        reason = f" ({r.refusal_reason})" if r.answer.refused else ""
        print(f"\n{r.answer.model}, {r.answer.latency_s:.1f}s{reason}\n{r.answer.text}")
        return

    with open(args.questions, encoding="utf-8") as f:
        questions = [Question.model_validate_json(line) for line in f if line.strip()]
    questions = [q for q in questions if args.split in (None, q.split)]
    out = open(args.output, "w", encoding="utf-8") if args.output else None
    try:
        for i, q in enumerate(questions, start=1):
            try:
                r = pipeline.answer(q)
            except LLMError as e:  # one failed call must not lose a long run
                print(f"[{i}/{len(questions)}] {q.id} ERROR {e}")
                continue
            if out:
                out.write(json.dumps(r.to_record(), ensure_ascii=False) + "\n")
                out.flush()
            print(
                f"[{i}/{len(questions)}] {q.id} refused={r.answer.refused} "
                f"cited={r.answer.citations} {r.answer.latency_s:.1f}s"
            )
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
