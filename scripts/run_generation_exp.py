"""Answer the open questions with a system, then score the answers.

python -m scripts.run_generation_exp --system rag                      # dev split, FR/EN/AR
python -m scripts.run_generation_exp --system b0 --langs fr
python -m scripts.run_generation_exp --system rag --crosslingual translate --tag translate
python -m scripts.run_generation_exp --system rag --rescore "" --tag v2   # no LLM call

Answers go to results/generation/<split>_<system>[_<tag>].jsonl. A run is resumable: questions
already in that file are skipped. ``--rescore SOURCE_TAG`` re-applies the current
post-processing (refusal detection, citation checks) to the raw outputs of an earlier run,
so a rule change is measured on identical generations. The report (.json), the summary and
the per-question scores (.csv) sit next to the answers, with the model, prompt hash and date.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone

import yaml

from src.common import config
from src.common.schemas import Chunk, Question, RetrievedChunk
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


def run_name(split: str, system: str, tag: str) -> str:
    return f"{split}_{system}" + (f"_{tag}" if tag else "")


def rescore(record: dict, question: Question, chunks: dict[str, Chunk]) -> dict:
    """Post-process a saved raw output again with the current rules."""
    from src.generation.b0 import postprocess_b0
    from src.generation.rag_answer import NO_LLM, postprocess_open

    if record["model"] == NO_LLM:  # refused by the retrieval gate: nothing was generated
        return record
    if record["retrieved_ids"]:
        hits = [
            RetrievedChunk(chunk=chunks[cid], score=0.0, rank=r)
            for r, cid in enumerate(record["retrieved_ids"], start=1)
        ]
        result = postprocess_open(question, hits, record["raw_output"], record["model"])
    else:
        result = postprocess_b0(question, record["raw_output"], record["model"])
    result.answer.latency_s = record["latency_s"]
    extra = {k: v for k, v in record.items() if k == "searched_queries"}
    return {**result.to_record(), **extra}


def build_system(args, cfg: RetrievalConfig, chunks: list[Chunk]):
    llm = LLMClient(model=args.model)
    if args.system == "b0":
        from src.generation.b0 import NoRetrievalBaseline

        return NoRetrievalBaseline(llm), None
    from src.generation.rag_answer import RAGPipeline
    from src.retrieval.config import build_retrievers

    retriever = build_retrievers([cfg.retriever], chunks, cfg)[cfg.retriever]
    if args.crosslingual != "direct":
        from src.crosslingual.retriever import CrossLingualRetriever
        from src.crosslingual.translate import QueryTranslator

        retriever = CrossLingualRetriever(retriever, QueryTranslator(llm), args.crosslingual)
    return RAGPipeline(retriever, llm, min_score=args.min_score), retriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", choices=["rag", "b0"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--langs", nargs="+", default=["fr", "en", "ar"])
    parser.add_argument("--crosslingual", choices=["direct", "translate", "both"], default="direct")
    parser.add_argument("--min-score", type=float, help="RAG retrieval gate")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--tag", default="", help="Suffix of the output files")
    parser.add_argument("--rescore", metavar="SOURCE_TAG", help="Re-post-process a run")
    parser.add_argument("--limit", type=int, help="First N questions per language (smoke test)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.split == "test":
        print("Test split: run once, with the configuration chosen on dev.")

    cfg = RetrievalConfig.model_validate(yaml.safe_load(FINAL_CONFIG.read_text(encoding="utf-8")))
    chunks = load_chunks(chunks_path(cfg.chunking))
    questions: list[Question] = []
    for lang in args.langs:
        items = [i for f in question_files(lang) for i in load_eval_items(f, args.split)]
        questions += resolve_gold(items[: args.limit], chunks)
    wanted = {q.id: q for q in questions}

    name = run_name(args.split, args.system, args.tag)
    out_path = RESULTS_DIR / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.rescore is not None:
        source = RESULTS_DIR / f"{run_name(args.split, args.system, args.rescore)}.jsonl"
        if source == out_path:
            parser.error("--rescore needs a --tag different from the source run")
        chunk_map = {c.id: c for c in chunks}
        records = [
            rescore(r, wanted[r["question_id"]], chunk_map)
            for r in load_records(source)
            if r["question_id"] in wanted
        ]
        with open(out_path, "w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        print(f"{name}: {len(records)} answers re-post-processed from {source.name}")
    else:
        system, retriever = build_system(args, cfg, chunks)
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
                record = result.to_record()
                if retriever is not None and hasattr(retriever, "last_queries"):
                    record["searched_queries"] = retriever.last_queries
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                a = result.answer
                print(f"[{i}/{len(todo)}] {q.id} refused={a.refused} {a.latency_s:.0f}s")

    records = [r for r in load_records(out_path) if r["question_id"] in wanted]
    report = evaluate(records, questions, chunks)
    report["run"] = {
        "system": args.system,
        "split": args.split,
        "model": args.model,
        "prompt_sha": prompt_hash(),
        "retrieval": cfg.model_dump() if args.system == "rag" else None,
        "crosslingual": args.crosslingual if args.system == "rag" else None,
        "min_score": args.min_score,
        "rescored_from": args.rescore,
        "seed": config.SEED,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_summary_csv(report, out_path.with_suffix(".csv"), label=name)
    with open(RESULTS_DIR / f"{name}_per_question.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["per_question"][0]))
        writer.writeheader()
        writer.writerows(report["per_question"])
    for slice_name, row in [("overall", report["overall"]), *report["by_lang"].items()]:
        keys = ("refusal_accuracy", "correct_refusal_rate", "gold_recall", "citation_hit")
        print(slice_name, {k: row[k] for k in keys})
    if report["missing_answers"]:
        print("Missing (rerun to retry):", report["missing_answers"])


if __name__ == "__main__":
    main()
