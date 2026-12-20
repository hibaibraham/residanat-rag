"""Question and Answer schemas.
Owner: Hiba (H2)
Contract frozen after 29 Nov 2026 - changes require approval from both team members.
"""
from typing import Literal
from pydantic import BaseModel, Field

Lang = Literal["fr", "en", "ar", "darija"]


class Question(BaseModel):
    """An evaluation question (open-ended or MCQ)."""
    
    id: str = Field(..., description="Unique question identifier")
    text: str = Field(..., description="Question text")
    lang: Lang = Field(..., description="Question language")
    type: Literal["open", "mcq"] = Field(..., description="Question type")
    options: dict[str, str] = Field(default_factory=dict, description="MCQ options: {'A': '...', 'B': '...', ...}")
    gold_answer: str | None = Field(None, description="Reference answer for open questions")
    gold_options: list[str] = Field(default_factory=list, description="Correct option(s) for MCQ: ['A', 'C']")
    gold_chunk_ids: list[str] = Field(default_factory=list, description="IDs of relevant chunks")
    module: str | None = Field(None, description="Medical module")
    answerable: bool = Field(True, description="Whether the question is answerable from the corpus")
    split: Literal["dev", "test"] = Field("dev", description="Dataset split")


class Answer(BaseModel):
    """A generated answer to a question."""
    
    question_id: str = Field(..., description="ID of the question being answered")
    text: str = Field(..., description="Generated answer text")
    selected_options: list[str] = Field(default_factory=list, description="Selected MCQ options")
    citations: list[str] = Field(default_factory=list, description="Cited chunk IDs")
    refused: bool = Field(False, description="Whether the model refused to answer")
    model: str = Field(..., description="Model used for generation")
    latency_s: float = Field(0.0, description="Generation latency in seconds")
