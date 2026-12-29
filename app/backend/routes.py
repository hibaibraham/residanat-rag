"""HTTP routes of the study assistant. The contract is documented in docs/api.md."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from src.common.schemas import Lang, Question
from src.generation.llm_client import LLMError
from src.generation.rag_answer import RAGPipeline, RAGResult, RefusalReason

DISCLAIMER = {
    "fr": "Prototype de recherche pour la révision. Ne constitue pas un avis médical.",
    "en": "Research prototype for exam revision. Not medical advice.",
    "ar": "نموذج بحثي للمراجعة، ولا يُعدّ استشارة طبية.",
    "darija": "نموذج بحثي للمراجعة، ولا يُعدّ استشارة طبية.",
}

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
OptionKey = Literal["A", "B", "C", "D", "E"]

router = APIRouter()


class AskRequest(BaseModel):
    question: Text
    lang: Lang = "fr"


class MCQRequest(AskRequest):
    options: dict[OptionKey, Text] = Field(min_length=2)


class Source(BaseModel):
    id: str
    title: str
    section: str | None
    page: int | None
    url: str | None
    source: str
    version: str | None
    text: str
    rank: int
    score: float
    cited: bool


class AnswerResponse(BaseModel):
    answer: str
    selected_options: list[str]
    refused: bool
    refusal_reason: RefusalReason | None
    citations: list[str]
    sources: list[Source]
    model: str
    latency_s: float
    disclaimer: str


def to_response(result: RAGResult, lang: Lang) -> AnswerResponse:
    answer = result.answer
    return AnswerResponse(
        answer=answer.text,
        selected_options=answer.selected_options,
        refused=answer.refused,
        refusal_reason=result.refusal_reason,
        citations=answer.citations,
        sources=[
            Source(
                id=h.chunk.id,
                title=h.chunk.doc_title,
                section=h.chunk.section,
                page=h.chunk.page,
                url=h.chunk.url,
                source=h.chunk.source,
                version=h.chunk.version,
                text=h.chunk.text,
                rank=h.rank,
                score=h.score,
                cited=h.chunk.id in answer.citations,
            )
            for h in result.hits
        ],
        model=answer.model,
        latency_s=round(answer.latency_s, 2),
        disclaimer=DISCLAIMER[lang],
    )


def _answer(request: Request, question: Question) -> AnswerResponse:
    pipeline: RAGPipeline = request.app.state.pipeline
    try:
        return to_response(pipeline.answer(question), question.lang)
    except LLMError as e:
        raise HTTPException(503, "Language model unavailable. Is Ollama running?") from e


# Plain ``def``: FastAPI runs these blocking calls in a thread, /health stays responsive.
@router.post("/ask")
def ask(body: AskRequest, request: Request) -> AnswerResponse:
    return _answer(request, Question(id="api", text=body.question, lang=body.lang, type="open"))


@router.post("/mcq")
def mcq(body: MCQRequest, request: Request) -> AnswerResponse:
    return _answer(
        request,
        Question(id="api", text=body.question, lang=body.lang, type="mcq", options=body.options),
    )


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    return {"status": "ok", "model": request.app.state.pipeline.llm.model}
