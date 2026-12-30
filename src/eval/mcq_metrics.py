"""MCQ scores, as in the MediQAl paper.

- ``exact``: the selected set equals the gold set (accuracy for mcqu, EMR for mcqm).
- ``hamming``: |pred ∩ gold| / |pred ∪ gold|, partial credit for mcqm (equal to ``exact``
  for mcqu answered with one option).
- An abstention (refusal, unparsable output) scores 0 on both: an exam sheet left blank
  earns nothing. ``exact_answered`` gives the accuracy on the answered items only.

python -m src.eval.mcq_metrics results/mcq/dev_rag.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from src.mcq.mcq_pipeline import says_not_covered
from src.mcq.mediqal_loader import MCQItem


@dataclass
class MCQScore:
    question_id: str
    kind: str
    module: str
    question_type: str
    gold: str
    predicted: str
    refused: bool
    exact: float
    hamming: float
    not_covered: bool  # forced RAG mode: the model flagged missing passages


def hamming_score(pred: set[str], gold: set[str]) -> float:
    union = pred | gold
    return len(pred & gold) / len(union) if union else 1.0


def score_item(record: dict, item: MCQItem) -> MCQScore:
    gold = set(item.question.gold_options)
    pred = set() if record["refused"] else set(record["selected_options"])
    return MCQScore(
        question_id=item.question.id,
        kind=item.kind,
        module=item.question.module or "",
        question_type=item.question_type,
        gold=",".join(sorted(gold)),
        predicted=",".join(sorted(pred)),
        refused=record["refused"],
        exact=float(pred == gold),
        hamming=hamming_score(pred, gold) if pred else 0.0,
        not_covered=not record["refused"] and says_not_covered(record["text"]),
    )


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def aggregate(scores: Sequence[MCQScore], with_ci: bool = False) -> dict[str, float | None]:
    answered = [s for s in scores if not s.refused]
    out: dict[str, float | None] = {
        "n": len(scores),
        "exact": _mean(s.exact for s in scores),
        "hamming": _mean(s.hamming for s in scores),
        "abstention_rate": _mean(float(s.refused) for s in scores),
        "exact_answered": _mean(s.exact for s in answered),
        "not_covered_rate": _mean(float(s.not_covered) for s in answered),
    }
    if with_ci and scores:
        from src.eval.retrieval_grid import bootstrap_ci

        for name in ("exact", "hamming"):
            lo, hi = bootstrap_ci([getattr(s, name) for s in scores])
            out[f"{name}_ci_low"], out[f"{name}_ci_high"] = round(lo, 4), round(hi, 4)
    return out


def _by(scores: Sequence[MCQScore], *fields: str) -> dict[str, dict]:
    groups: dict[str, list[MCQScore]] = defaultdict(list)
    for s in scores:
        groups["/".join(getattr(s, f) for f in fields)].append(s)
    return {k: aggregate(v) for k, v in sorted(groups.items())}


def evaluate(records: Iterable[dict], items: Sequence[MCQItem]) -> dict:
    by_id = {r["question_id"]: r for r in records}
    scores = [score_item(by_id[i.question.id], i) for i in items if i.question.id in by_id]
    return {
        "overall": aggregate(scores, with_ci=True),
        "by_kind": _by(scores, "kind"),
        "by_module": _by(scores, "module"),
        "by_kind_module": _by(scores, "kind", "module"),
        "by_question_type": _by(scores, "kind", "question_type"),
        "per_question": [asdict(s) for s in scores],
        "missing_answers": [i.question.id for i in items if i.question.id not in by_id],
    }


def save_summary_csv(report: dict, path: Path, label: str) -> None:
    rows = [{"run": label, "slice": "overall", **report["overall"]}]
    for group in ("by_kind", "by_module", "by_kind_module", "by_question_type"):
        rows += [{"run": label, "slice": k, **v} for k, v in report[group].items()]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_records(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    from src.mcq.mediqal_loader import EVAL_DIR, load_items

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--items", type=Path, default=EVAL_DIR / "dev.jsonl")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    report = evaluate(load_records(args.answers), load_items(args.items))
    print(json.dumps({k: report[k] for k in ("overall", "by_kind")}, indent=2))


if __name__ == "__main__":
    main()
