"""Direct cross-lingual retrieval versus translate-then-retrieve (objective 3).

python -m scripts.run_crosslingual_exp                       # dev split, EN and AR
python -m scripts.run_crosslingual_exp --retrievers bm25     # fast, no neural model

For each base retriever, query language and strategy (direct / translate / both, and the
Arabic normalisation on or off), Hit@k and MRR@10 on the answerable questions. French
questions are not run: they are never translated. Translations are cached and written to
results/crosslingual/<split>_translations.csv for the error analysis.
"""

from __future__ import annotations

import argparse
import csv
import sys

import yaml

from src.common import config
from src.crosslingual.retriever import CrossLingualRetriever
from src.crosslingual.translate import QueryTranslator
from src.eval.gold_passages import load_eval_items, resolve_gold
from src.eval.retrieval_grid import bootstrap_ci, question_files
from src.eval.retrieval_metrics import evaluate_retriever
from src.generation.llm_client import LLMClient
from src.retrieval.config import FINAL_CONFIG, RetrievalConfig, build_retrievers, chunks_path
from src.retrieval.corpus import load_chunks

RESULTS_DIR = config.ROOT / "results" / "crosslingual"
VARIANTS = [  # (strategy, normalise Arabic)
    ("direct", False),
    ("direct", True),
    ("translate", False),
    ("translate", True),
    ("both", False),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--langs", nargs="+", default=["en", "ar"])
    parser.add_argument("--retrievers", nargs="+", default=None, help="Default: bm25 + final")
    parser.add_argument("--model", default=config.LLM_MODEL, help="Translation model")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = RetrievalConfig.model_validate(yaml.safe_load(FINAL_CONFIG.read_text(encoding="utf-8")))
    names = args.retrievers or list(dict.fromkeys(["bm25", cfg.retriever]))
    chunks = load_chunks(chunks_path(cfg.chunking))
    questions = {
        lang: resolve_gold(
            [i for f in question_files(lang) for i in load_eval_items(f, args.split)], chunks
        )
        for lang in args.langs
    }
    translator = QueryTranslator(LLMClient(model=args.model))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Translate everything first, so the table below is not slowed by the LLM.
    rows_t = []
    for lang, qs in questions.items():
        for q in qs:
            rows_t.append(
                {
                    "question_id": q.id,
                    "lang": lang,
                    "query": q.text,
                    "translation": translator.translate(q.text),
                }
            )
    with open(
        RESULTS_DIR / f"{args.split}_translations.csv", "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_t[0]))
        writer.writeheader()
        writer.writerows(rows_t)
    print(f"{len(rows_t)} queries translated with {args.model}")

    summary, details = [], []
    for name, base in build_retrievers(names, chunks, cfg).items():
        for lang, qs in questions.items():
            for strategy, norm in VARIANTS:
                if norm and lang != "ar":
                    continue
                retriever = CrossLingualRetriever(base, translator, strategy, normalize_ar=norm)
                report = evaluate_retriever(retriever, qs, k_values=(1, 3, 5, 10))
                mrrs = [row["mrr"] for row in report["per_question"]]
                low, high = bootstrap_ci(mrrs) if mrrs else (0.0, 0.0)
                variant = strategy + ("+norm" if norm else "")
                o = report["overall"]
                summary.append(
                    {
                        "split": args.split,
                        "retriever": name,
                        "lang": lang,
                        "strategy": variant,
                        "n": int(o["n_questions"]),
                        "hit@1": round(o["hit@1"], 4),
                        "hit@5": round(o["hit@5"], 4),
                        "hit@10": round(o["hit@10"], 4),
                        "mrr@10": round(o["mrr"], 4),
                        "mrr_ci_low": round(low, 4),
                        "mrr_ci_high": round(high, 4),
                    }
                )
                for row in report["per_question"]:
                    details.append(
                        {
                            "retriever": name,
                            "strategy": variant,
                            "question_id": row["question_id"],
                            "hit@5": row["hit@5"],
                            "mrr": round(row["mrr"], 4),
                        }
                    )
                s = summary[-1]
                print(
                    f"{name:14} {lang} {variant:15} hit@1={s['hit@1']:.2f} "
                    f"hit@5={s['hit@5']:.2f} mrr={s['mrr@10']:.2f}"
                )

    for rows, path in (
        (summary, f"{args.split}_summary.csv"),
        (details, f"{args.split}_per_question.csv"),
    ):
        with open(RESULTS_DIR / path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
