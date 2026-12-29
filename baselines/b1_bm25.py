"""Baseline B1: Okapi BM25 retrieval evaluation.

Usage:
    python -m baselines.b1_bm25 \
        --chunks data/processed/chunks_structure.jsonl \
        --questions data/samples/sample_questions.jsonl \
        --output results/b1_bm25.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.common.schemas import Chunk, Question
from src.eval.retrieval_metrics import (
    evaluate_retriever,
    load_questions,
    save_report_json,
    save_summary_csv,
)
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.corpus import load_chunks


def run_b1_bm25(
    chunks: list[Chunk],
    questions: Sequence[Question],
    k_values: Sequence[int] = (1, 3, 5, 10),
    k1: float = 1.5,
    b: float = 0.75,
    doc_level: bool = False,
) -> dict[str, object]:
    """Index ``chunks`` with BM25 and evaluate against ``questions``."""
    retriever = BM25Retriever(chunks, k1=k1, b=b)
    report = evaluate_retriever(retriever, questions, k_values=k_values, doc_level=doc_level)
    report["baseline"] = "b1_bm25"
    report["params"] = {"k1": k1, "b": b}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baseline B1 (BM25 retrieval).")
    parser.add_argument("--chunks", type=Path, required=True, help="Chunks JSONL path")
    parser.add_argument("--questions", type=Path, required=True, help="Questions JSONL path")
    parser.add_argument("--split", default=None, choices=["dev", "test"])
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--doc-level", action="store_true")
    parser.add_argument("--output", "-o", type=Path, default=None, help="JSON report path")
    parser.add_argument("--csv", type=Path, default=None, help="Summary CSV path")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    questions = load_questions(args.questions, split=args.split)
    report = run_b1_bm25(
        chunks,
        questions,
        k_values=args.k,
        k1=args.k1,
        b=args.b,
        doc_level=args.doc_level,
    )
    if args.output:
        save_report_json(report, args.output)
    if args.csv:
        save_summary_csv(report, args.csv, label="b1_bm25")

    overall = report["overall"]
    print(f"B1 BM25 ({int(overall['n_questions'])} questions, skipped {report['skipped']}):")
    for key, val in overall.items():
        if key != "n_questions":
            print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
