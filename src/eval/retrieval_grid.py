"""Compare retrieval configurations x chunkings x languages on one split."""

from __future__ import annotations

import csv
import random
import time
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from src.common import config
from src.common.schemas import Lang
from src.eval.gold_passages import load_eval_items, resolve_gold
from src.eval.retrieval_metrics import evaluate_retriever
from src.retrieval.config import Chunking, RetrievalParams, build_retrievers, chunks_path
from src.retrieval.corpus import load_chunks
from src.retrieval.factory import RetrieverName

EVAL_DIR = config.DATA_DIR / "eval" / "open_questions"


class GridConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunkings: list[Chunking]
    retrievers: list[RetrieverName]
    languages: list[Lang]
    k_values: list[int]
    params: RetrievalParams


def load_grid(path: str | Path) -> GridConfig:
    with open(path, encoding="utf-8") as f:
        return GridConfig.model_validate(yaml.safe_load(f))


def question_files(lang: str, eval_dir: Path = EVAL_DIR) -> list[Path]:
    """Every author's file for a language: fr_rihem.jsonl, fr_hiba.jsonl..."""
    files = sorted(eval_dir.glob(f"{lang}_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No {lang}_*.jsonl question file in {eval_dir}")
    return files


def bootstrap_ci(values: Sequence[float], n: int = 2000) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean, resampling questions."""
    rng = random.Random(config.SEED)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def run_grid(grid: GridConfig, split: str) -> tuple[list[dict], list[dict]]:
    """Return (summary rows, per-question rows)."""
    summary: list[dict] = []
    details: list[dict] = []
    for chunking in grid.chunkings:
        chunks = load_chunks(chunks_path(chunking))
        questions = {
            lang: resolve_gold(
                [it for path in question_files(lang) for it in load_eval_items(path, split)],
                chunks,
            )
            for lang in grid.languages
        }
        for name, retriever in build_retrievers(grid.retrievers, chunks, grid.params).items():
            for lang, qs in questions.items():
                t0 = time.perf_counter()
                report = evaluate_retriever(retriever, qs, grid.k_values)
                scored = report["per_question"]
                elapsed = time.perf_counter() - t0
                low, high = bootstrap_ci([row["mrr"] for row in scored])
                overall = report["overall"]
                summary.append(
                    {
                        "split": split,
                        "chunking": chunking,
                        "retriever": name,
                        "lang": lang,
                        "n": len(scored),
                        **{f"hit@{k}": round(overall[f"hit@{k}"], 4) for k in grid.k_values},
                        "mrr@10": round(overall["mrr"], 4),
                        "mrr_ci_low": round(low, 4),
                        "mrr_ci_high": round(high, 4),
                        "ms_per_query": round(1000 * elapsed / len(scored), 1),
                    }
                )
                details += [
                    {
                        "chunking": chunking,
                        "retriever": name,
                        "question_id": row["question_id"],
                        "lang": lang,
                        "module": row["module"],
                        "mrr": round(row["mrr"], 4),
                        "top1": row["retrieved_ids"][0] if row["retrieved_ids"] else "",
                        "gold": " ".join(row["gold_ids"]),
                    }
                    for row in scored
                ]
    return summary, details


def macro_mrr(summary: Sequence[dict]) -> dict[tuple[str, str], float]:
    """MRR@10 averaged over languages, best first, keyed by (chunking, retriever)."""
    groups: dict[tuple[str, str], list[float]] = {}
    for row in summary:
        groups.setdefault((row["chunking"], row["retriever"]), []).append(row["mrr@10"])
    means = {key: sum(v) / len(v) for key, v in groups.items()}
    return dict(sorted(means.items(), key=lambda kv: -kv[1]))


def write_csv(rows: Sequence[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
