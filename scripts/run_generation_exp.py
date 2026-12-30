"""Answer the open questions with a system, then score the answers.

python -m scripts.run_generation_exp --system rag            # dev split, FR/EN/AR
python -m scripts.run_generation_exp --system b0 --langs fr
python -m scripts.run_generation_exp --system rag --min-score 2.0 --tag gate2

Answers go to results/generation/<split>_<system>[_<tag>].jsonl. A run is resumable: questions
already in that file are skipped. The report (.json) and summary (.csv) sit next to it, with
the model, prompt hash and date, since LLM outputs vary between versions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone

import yaml

from src.common import config
from src.eval.answer_metrics import evaluate, load_records, save_summary_csv
from src.eval.gold_passages import load_eval_items, resolve_gold
from src.eval.retrieval_grid import question_files
from src.generation import prompts
from src.generation.llm_client import LLMClient, LLMError
from src.retrieval.config import FINAL_CONFIG, RetrievalConfig, chunks_path
from src.retrieval.corpus import load_chunks

RESULTS_DIR = config.ROOT / "results" / "generation"


def prompt_hash() -> str:
    text = prompts.SYSTEM_OPEN + prompts.SYSTEM_MCQ + prompts.no_context_prompt("", "fr")[0]
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", choices=["rag", "b0"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--langs", nargs="+", default=["fr", "en", "ar"])
    parser.add_argument("--min-score", type=float, help="RAG retrieval gate")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--tag", default="", help="Suffix of the output files")
    parser.add_argument("--limit", type=int, help="First N questions per language (smoke test)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.split == "test":
        print("Test split: run once, with the configuration chosen on dev.")

    cfg = RetrievalConfig.model_validate(yaml.safe_load(FINAL_CONFIG.read_text(encoding="utf-8")))
    chunks = load_chunks(chunks_path(cfg.chunking))
    questions = []
    for lang in args.langs:
        items = [i for f in question_files(lang) for i in load_eval_items(f, args.split)]
        questions += resolve_gold(items[: args.limit], chunks)

    llm = LLMClient(model=args.model)
    if args.system == "rag":
        from src.generation.rag_answer import RAGPipeline
        from src.retrieval.config import build_retrievers

        retriever = build_retrievers([cfg.retriever], chunks, cfg)[cfg.retriever]
        system = RAGPipeline(retriever, llm, min_score=args.min_score)
    else:
        from src.generation.b0 import NoRetrievalBaseline

        system = NoRetrievalBaseline(llm)

    name = f"{args.split}_{args.system}" + (f"_{args.tag}" if args.tag else "")
    out_path = RESULTS_DIR / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["question_id"] for r in load_records(out_path)} if out_path.exists() else set()
    todo = [q for q in questions if q.id not in done]
    print(f"{name}: {len(questions)} questions, {len(done)} already answered")

    with open(out_path, "a", encoding="utf-8") as out:
        for i, q in enumerate(todo, start=1):
            try:
                result = system.answer(q)
            except LLMError as e:  # rerun the script to retry the failed ones
                print(f"[{i}/{len(todo)}] {q.id} ERROR {e}")
                continue
            out.write(json.dumps(result.to_record(), ensure_ascii=False) + "\n")
            out.flush()
            a = result.answer
            print(f"[{i}/{len(todo)}] {q.id} refused={a.refused} {a.latency_s:.0f}s")

    records = [r for r in load_records(out_path) if r["question_id"] in {q.id for q in questions}]
    report = evaluate(records, questions, chunks)
    report["run"] = {
        "system": args.system,
        "split": args.split,
        "model": args.model,
        "prompt_sha": prompt_hash(),
        "retrieval": cfg.model_dump() if args.system == "rag" else None,
        "min_score": args.min_score,
        "seed": config.SEED,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report_path = out_path.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    save_summary_csv(report, out_path.with_suffix(".csv"), label=name)
    for slice_name, row in [("overall", report["overall"]), *report["by_lang"].items()]:
        keys = ("refusal_accuracy", "gold_recall", "citation_hit", "numeric_fidelity")
        print(slice_name, {k: row[k] for k in keys})
    if report["missing_answers"]:
        print("Missing (rerun to retry):", report["missing_answers"])


if __name__ == "__main__":
    main()
