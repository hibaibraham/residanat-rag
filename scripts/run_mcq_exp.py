"""Answer the MediQAl MCQ with a system, then score the answers.

python -m src.mcq.mediqal_loader --n-per-module 6                 # once: data/eval/mediqal/dev.jsonl
python -m scripts.run_mcq_exp --system b0
python -m scripts.run_mcq_exp --system rag --forced               # always picks an option
python -m scripts.run_mcq_exp --system rag                        # may abstain ([NO_ANSWER])

Answers go to results/mcq/<split>_<system>[_forced][_<tag>].jsonl; a run is resumable.
``--single-hint`` tells the model that mcqu items have exactly one correct option (MediQAl
states it in its instructions); without it, the model must find out the number by itself.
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
from src.eval.mcq_metrics import evaluate, load_records, save_summary_csv
from src.generation import prompts
from src.generation.llm_client import LLMClient, LLMError
from src.mcq.mediqal_loader import EVAL_DIR, REVISION, load_items
from src.retrieval.config import FINAL_CONFIG, RetrievalConfig, chunks_path
from src.retrieval.corpus import load_chunks

RESULTS_DIR = config.ROOT / "results" / "mcq"


def prompt_hash(forced: bool) -> str:
    rule = prompts.MCQ_FORCED if forced else prompts.MCQ_MAY_REFUSE
    text = prompts.SYSTEM_MCQ + rule + prompts.SYSTEM_MCQ_NO_CONTEXT
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def run_name(args) -> str:
    parts = [args.split, args.system]
    if args.system == "rag" and args.forced:
        parts.append("forced")
    if args.tag:
        parts.append(args.tag)
    return "_".join(parts)


def build_system(args, cfg: RetrievalConfig):
    llm = LLMClient(model=args.model)
    if args.system == "b0":
        from src.mcq.mcq_pipeline import MCQNoRetrievalBaseline

        return MCQNoRetrievalBaseline(llm)
    from src.generation.rag_answer import RAGPipeline
    from src.retrieval.config import build_retrievers

    chunks = load_chunks(chunks_path(cfg.chunking))
    retriever = build_retrievers([cfg.retriever], chunks, cfg)[cfg.retriever]
    return RAGPipeline(retriever, llm, mcq_allow_refusal=not args.forced)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--system", choices=["rag", "b0"], required=True)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--kind", choices=["mcqu", "mcqm"], help="Default: both")
    parser.add_argument("--forced", action="store_true", help="RAG: never abstain")
    parser.add_argument("--single-hint", action="store_true", help="Say mcqu has one answer")
    parser.add_argument("--model", default=config.LLM_MODEL)
    parser.add_argument("--tag", default="")
    parser.add_argument("--limit", type=int, help="First N items (smoke test)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    items_path = EVAL_DIR / f"{args.split}.jsonl"
    if not items_path.exists():
        parser.error(f"{items_path} missing: run python -m src.mcq.mediqal_loader first")
    items = load_items(items_path, args.kind)[: args.limit]

    name = run_name(args)
    out_path = RESULTS_DIR / f"{name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = RetrievalConfig.model_validate(yaml.safe_load(FINAL_CONFIG.read_text(encoding="utf-8")))

    done = {r["question_id"] for r in load_records(out_path)} if out_path.exists() else set()
    todo = [i for i in items if i.question.id not in done]
    print(f"{name}: {len(items)} MCQ, {len(done)} already answered")
    if todo:
        system = build_system(args, cfg)
        with open(out_path, "a", encoding="utf-8") as out:
            for n, item in enumerate(todo, start=1):
                single = (item.kind == "mcqu") if args.single_hint else None
                try:
                    result = system.answer(item.question, single=single)
                except LLMError as e:  # rerun the script to retry the failed ones
                    print(f"[{n}/{len(todo)}] {item.question.id} ERROR {e}")
                    continue
                out.write(json.dumps(result.to_record(), ensure_ascii=False) + "\n")
                out.flush()
                a = result.answer
                gold = ",".join(item.question.gold_options)
                print(
                    f"[{n}/{len(todo)}] {item.question.id} pred={','.join(a.selected_options)}"
                    f" gold={gold} {a.latency_s:.0f}s"
                )

    wanted = {i.question.id for i in items}
    records = [r for r in load_records(out_path) if r["question_id"] in wanted]
    report = evaluate(records, items)
    report["run"] = {
        "system": args.system,
        "split": args.split,
        "forced": args.forced if args.system == "rag" else None,
        "single_hint": args.single_hint,
        "model": args.model,
        "prompt_sha": prompt_hash(args.forced),
        "dataset_revision": REVISION,
        "retrieval": cfg.model_dump() if args.system == "rag" else None,
        "seed": config.SEED,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_path.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_summary_csv(report, out_path.with_suffix(".csv"), label=name)
    if report["per_question"]:
        with open(RESULTS_DIR / f"{name}_per_question.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["per_question"][0]))
            writer.writeheader()
            writer.writerows(report["per_question"])
    for slice_name, row in [("overall", report["overall"]), *report["by_kind"].items()]:
        print(slice_name, row)
    if report["missing_answers"]:
        print("Missing (rerun to retry):", report["missing_answers"])


if __name__ == "__main__":
    main()
