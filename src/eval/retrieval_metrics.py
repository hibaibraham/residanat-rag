"""Retrieval evaluation metrics: Recall@k, Precision@k, Hit@k, MRR, NDCG@k.

Reports overall metrics plus breakdowns by language (``fr``, ``en``, ``ar``,
``darija``) and by résidanat module.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from src.common.schemas import Question, Retriever


def _doc_id(chunk_id: str) -> str:
    """Strip the ``#<idx>`` suffix to allow document-level evaluation."""
    return chunk_id.split("#", 1)[0]


def load_questions(
    path: str | Path,
    split: str | None = None,
    lang: str | None = None,
) -> list[Question]:
    """Load ``Question`` records from a JSONL file with optional filtering."""
    questions: list[Question] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = Question.model_validate_json(line)
            if split is not None and q.split != split:
                continue
            if lang is not None and q.lang != lang:
                continue
            questions.append(q)
    return questions


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> float:
    gold = set(gold_ids)
    if not gold or k <= 0:
        return 0.0
    hits = gold.intersection(retrieved_ids[:k])
    return len(hits) / len(gold)


def precision_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> float:
    gold = set(gold_ids)
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for cid in top if cid in gold)
    return hits / k


def hit_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> float:
    gold = set(gold_ids)
    if not gold or k <= 0:
        return 0.0
    return 1.0 if any(cid in gold for cid in retrieved_ids[:k]) else 0.0


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    gold_ids: Iterable[str],
    k: int | None = None,
) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    window = retrieved_ids[:k] if k is not None else retrieved_ids
    for rank, cid in enumerate(window, start=1):
        if cid in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int) -> float:
    """Binary-relevance NDCG@k."""
    gold = set(gold_ids)
    if not gold or k <= 0:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in gold and cid not in seen:
            seen.add(cid)
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _aggregate_rows(rows: Sequence[dict[str, float]], k_values: Sequence[int]) -> dict[str, float]:
    n = len(rows)
    if n == 0:
        return {"n_questions": 0}
    summary: dict[str, float] = {"n_questions": float(n)}
    metric_keys = ["mrr"]
    for k in k_values:
        metric_keys.extend([f"recall@{k}", f"hit@{k}", f"precision@{k}", f"ndcg@{k}"])
    for key in metric_keys:
        summary[key] = round(sum(row[key] for row in rows) / n, 6)
    return summary


def evaluate_retriever(
    retriever: Retriever,
    questions: Sequence[Question],
    k_values: Sequence[int] = (1, 3, 5, 10),
    doc_level: bool = False,
) -> dict[str, object]:
    """Evaluate a ``Retriever`` over questions with gold chunk IDs.

    Unanswerable questions or questions without ``gold_chunk_ids`` are counted
    under ``skipped`` and excluded from recall/MRR denominators.
    """
    sorted_k = sorted(set(k_values))
    if not sorted_k or sorted_k[0] <= 0:
        raise ValueError(f"k_values must contain positive integers, got {k_values}")
    max_k = sorted_k[-1]

    overall_rows: list[dict[str, float]] = []
    by_lang: dict[str, list[dict[str, float]]] = defaultdict(list)
    by_module: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_question: list[dict[str, object]] = []
    skipped = 0

    for q in questions:
        if not q.answerable or not q.gold_chunk_ids:
            skipped += 1
            continue

        hits = retriever.search(q.text, k=max_k)
        retrieved = [_doc_id(h.chunk.id) for h in hits] if doc_level else [h.chunk.id for h in hits]
        gold = (
            list(dict.fromkeys(_doc_id(cid) for cid in q.gold_chunk_ids))
            if doc_level
            else q.gold_chunk_ids
        )

        row: dict[str, float] = {"mrr": reciprocal_rank(retrieved, gold, k=max_k)}
        for k in sorted_k:
            row[f"recall@{k}"] = recall_at_k(retrieved, gold, k)
            row[f"hit@{k}"] = hit_at_k(retrieved, gold, k)
            row[f"precision@{k}"] = precision_at_k(retrieved, gold, k)
            row[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold, k)

        overall_rows.append(row)
        by_lang[q.lang].append(row)
        by_module[q.module or "unclassified"].append(row)
        per_question.append(
            {
                "question_id": q.id,
                "lang": q.lang,
                "module": q.module,
                "retrieved_ids": [h.chunk.id for h in hits],
                "gold_ids": q.gold_chunk_ids,
                **row,
            }
        )

    return {
        "overall": _aggregate_rows(overall_rows, sorted_k),
        "by_lang": {
            lang: _aggregate_rows(rows, sorted_k) for lang, rows in sorted(by_lang.items())
        },
        "by_module": {
            mod: _aggregate_rows(rows, sorted_k) for mod, rows in sorted(by_module.items())
        },
        "skipped": skipped,
        "doc_level": doc_level,
        "k_values": sorted_k,
        "per_question": per_question,
    }


def save_report_json(report: dict[str, object], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def save_summary_csv(
    report: dict[str, object],
    path: str | Path,
    label: str = "retriever",
) -> None:
    """Append or write a flat summary CSV with overall and per-language rows."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    k_values = report["k_values"]
    metric_cols = ["mrr"] + [
        f"{m}@{k}" for k in k_values for m in ("recall", "hit", "precision", "ndcg")
    ]
    fieldnames = ["model", "slice", "n_questions", *metric_cols]

    rows: list[dict[str, object]] = []
    overall = report["overall"]
    rows.append({"model": label, "slice": "overall", **overall})
    for lang, vals in report["by_lang"].items():
        rows.append({"model": label, "slice": f"lang:{lang}", **vals})

    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
