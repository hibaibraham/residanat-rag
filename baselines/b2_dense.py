"""Baseline B2: Multilingual dense retrieval evaluation.

Usage:
    python -m baselines.b2_dense \
        --chunks data/processed/chunks_structure.jsonl \
        --questions data/samples/sample_questions.jsonl \
        --model intfloat/multilingual-e5-small \
        --output results/b2_dense.json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from src.common import config
from src.common.schemas import Chunk, Question
from src.eval.retrieval_metrics import (
    evaluate_retriever,
    load_questions,
    save_report_json,
    save_summary_csv,
)
from src.retrieval.corpus import load_chunks
from src.retrieval.dense import DEFAULT_MODEL, DenseRetriever, Encoder


def run_b2_dense(
    chunks: list[Chunk],
    questions: Sequence[Question],
    k_values: Sequence[int] = (1, 3, 5, 10),
    model_name: str = DEFAULT_MODEL,
    index_dir: Path | None = config.INDEX_DIR,
    batch_size: int = 32,
    doc_level: bool = False,
    encoder: Encoder | None = None,
) -> dict[str, object]:
    """Index ``chunks`` with a dense multilingual encoder and evaluate."""
    retriever = DenseRetriever(
        chunks,
        model_name=model_name,
        index_dir=index_dir,
        batch_size=batch_size,
        encoder=encoder,
    )
    report = evaluate_retriever(retriever, questions, k_values=k_values, doc_level=doc_level)
    report["baseline"] = "b2_dense"
    report["params"] = {"model_name": model_name, "batch_size": batch_size}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Baseline B2 (multilingual dense retrieval).")
    parser.add_argument("--chunks", type=Path, required=True, help="Chunks JSONL path")
    parser.add_argument("--questions", type=Path, required=True, help="Questions JSONL path")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-cache", action="store_true", help="Disable embedding cache")
    parser.add_argument("--split", default=None, choices=["dev", "test"])
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5, 10])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--doc-level", action="store_true")
    parser.add_argument("--output", "-o", type=Path, default=None, help="JSON report path")
    parser.add_argument("--csv", type=Path, default=None, help="Summary CSV path")
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    questions = load_questions(args.questions, split=args.split)
    report = run_b2_dense(
        chunks,
        questions,
        k_values=args.k,
        model_name=args.model,
        index_dir=None if args.no_cache else config.INDEX_DIR,
        batch_size=args.batch_size,
        doc_level=args.doc_level,
    )
    if args.output:
        save_report_json(report, args.output)
    if args.csv:
        save_summary_csv(report, args.csv, label="b2_dense")

    overall = report["overall"]
    print(f"B2 Dense ({int(overall['n_questions'])} questions, skipped {report['skipped']}):")
    for key, val in overall.items():
        if key != "n_questions":
            print(f"  {key}: {val:.4f}")


if __name__ == "__main__":
    main()
