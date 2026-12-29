"""Gold passages that do not depend on the chunking.

Question files store, for each answerable question, one ``gold_passage``::

    {"doc_id": "wiki:Asthme", "section": "Traitement", "quote": "..."}

The quote is resolved to chunk ids at evaluation time, so the same questions can score
any chunking. A chunk is gold when it contains the whole quote.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from src.common.schemas import Chunk, Question
from src.eval.leakage_check import normalize_text


class GoldPassage(BaseModel):
    doc_id: str
    section: str | None = None
    quote: str


class EvalItem(BaseModel):
    question: Question
    gold: GoldPassage | None = None


def load_eval_items(path: str | Path, split: str | None = None) -> list[EvalItem]:
    """Read a question file, keeping the ``gold_passage`` field next to the shared schema."""
    items: list[EvalItem] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            gold = record.pop("gold_passage", None)
            question = Question.model_validate(record)
            if question.answerable and gold is None:
                raise ValueError(f"{question.id}: answerable question without gold_passage")
            if split is None or question.split == split:
                items.append(EvalItem(question=question, gold=gold))
    return items


def resolve_gold(items: Sequence[EvalItem], chunks: Sequence[Chunk]) -> list[Question]:
    """Fill ``gold_chunk_ids`` for this chunking; fail loudly if a quote is not found.

    With overlapping chunks a quote can sit in two of them. Use Hit@k (is the passage
    retrieved?) to compare chunkings: Recall@k would penalise that duplication.
    """
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.id.rsplit("#", 1)[0]].append(chunk)

    questions: list[Question] = []
    missing: list[str] = []
    for item in items:
        ids: list[str] = []
        if item.gold is not None:
            quote = f" {normalize_text(item.gold.quote)} "
            ids = [
                c.id
                for c in by_doc.get(item.gold.doc_id, [])
                if quote in f" {normalize_text(c.text)} "
            ]
            if not ids:
                missing.append(item.question.id)
        questions.append(item.question.model_copy(update={"gold_chunk_ids": ids}))
    if missing:
        raise ValueError(f"Gold quote not found inside a single chunk for: {missing}")
    return questions
