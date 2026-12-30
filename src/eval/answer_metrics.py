"""Answer-level metrics: refusal, correctness, citations, faithfulness, numeric fidelity.

Inputs are the answer records written by ``src.generation.rag_answer`` (one JSON per line:
the ``Answer`` fields plus ``retrieved_ids`` and ``refusal_reason``), the question files
and the chunks the answers were generated from.

Per answer:

- ``refusal_correct``: the system refused exactly when the question is unanswerable.
- ``f1`` and ``gold_recall``: content-word overlap with ``gold_answer`` (same language).
  Answers are longer than gold answers, so ``gold_recall`` is the more telling of the two.
- ``citation_hit``: one of the cited chunks contains the gold passage.
- ``faithfulness``: share of the answer's content words found in its support passages (the
  cited chunks, or every retrieved chunk when nothing is cited). Lexical, so it is only
  computed when answer and passages share a language; cross-lingual answers need a judge.
- ``numeric_fidelity``: share of the answer's numbers found in its support passages.
  Numbers do not depend on the language, so this one is comparable across FR, EN and AR.
- ``lang_match``: the answer is written in the language of the question.

Command line:
    python -m src.eval.answer_metrics --answers results/generation/dev_rag.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.common.schemas import Chunk, Question
from src.crosslingual.arabic_norm import detect_lang
from src.generation.prompts import CITATION_RE

# --- text normalisation -------------------------------------------------------------
_MARKS_RE = re.compile(r"[\u0300-\u036f\u064b-\u065f\u0670]")  # Latin accents, Arabic harakat
_ARABIC_LETTERS = str.maketrans({"ى": "ي", "ة": "ه", "ـ": None})  # alef variants: via NFD
_ARABIC_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
_WORD_RE = re.compile(r"\w+")

_STOPWORDS = set(
    # French
    "a au aux avec c ce ces cette chez comme d dans de des du elle elles en entre est et "
    "etre il ils j l la le les leur leurs lui m mais n ne nous on ou par pas plus pour qu "
    "que qui s sa se ses son sont sur t un une vous y "
    # English
    "an and are as at be by for from has have in is it its of on or that the their this "
    "to was were which with "
    # Arabic (after normalisation)
    "في من الي علي عن او و ان هو هي هذا هذه ذلك التي الذي مع ما لا ثم قد كل بين".split()
)


def normalize(text: str) -> str:
    """Lowercase; drop Latin accents and Arabic diacritics; unify Arabic letter variants."""
    text = unicodedata.normalize("NFD", text.lower())  # also splits أ إ آ into ا + mark
    return unicodedata.normalize("NFC", _MARKS_RE.sub("", text)).translate(_ARABIC_LETTERS)


def content_words(text: str) -> list[str]:
    """Content words, citations removed. Arabic gets a light prefix strip (و ال ب ل...)."""
    words = []
    for w in _WORD_RE.findall(normalize(CITATION_RE.sub(" ", text))):
        for prefix in _ARABIC_PREFIXES:
            if w.startswith(prefix) and len(w) > len(prefix) + 1:
                w = w[len(prefix) :]
                break
        # Numbers are compared by extract_numbers; single letters are mostly units (g/l).
        if w not in _STOPWORDS and len(w) > 1 and not any(ch.isdigit() for ch in w):
            words.append(w)
    return words


# Arabic-Indic and Persian digits; Arabic decimal separator.
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")
_THOUSANDS_RE = re.compile(r"(?<![\d.,])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d])")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def extract_numbers(text: str) -> list[str]:
    """Numbers in canonical form: "7,5" == "7.50" == "٧٫٥"; "150 000" == "150000".

    Citation ids (``wiki:X#3``) are removed first, so their indices are not counted.
    """
    text = CITATION_RE.sub(" ", text).translate(_DIGITS)
    text = _THOUSANDS_RE.sub(lambda m: re.sub(r"\D", "", m.group(0)), text)
    numbers = []
    for raw in _NUMBER_RE.findall(text):
        try:
            value = Decimal(raw.replace(",", "."))
        except InvalidOperation:
            continue
        numbers.append(format(value.normalize(), "f"))
    return numbers


# --- per-answer scores ----------------------------------------------------------------
@dataclass
class AnswerScore:
    question_id: str
    lang: str
    module: str | None
    answerable: bool
    refused: bool
    refusal_correct: bool
    cited: bool
    f1: float | None = None  # answerable questions only; 0.0 when refused
    gold_recall: float | None = None
    citation_hit: bool | None = None  # answerable and answered only
    faithfulness: float | None = None  # same-language answers only
    numbers_total: int = 0
    numbers_supported: int = 0
    lang_match: bool | None = None  # answered in the language of the question

    @property
    def numeric_fidelity(self) -> float | None:
        return self.numbers_supported / self.numbers_total if self.numbers_total else None


def overlap(answer: str, gold: str) -> tuple[float, float]:
    """(F1, recall of the gold terms) over content words and numbers, counting repeats."""
    pred = Counter(content_words(answer) + extract_numbers(answer))
    ref = Counter(content_words(gold) + extract_numbers(gold))
    common = sum((pred & ref).values())
    if not common:
        return 0.0, 0.0
    precision, recall = common / sum(pred.values()), common / sum(ref.values())
    return 2 * precision * recall / (precision + recall), recall


def score_answer(record: dict, question: Question, chunks: dict[str, Chunk]) -> AnswerScore:
    refused = bool(record["refused"])
    text = record["text"]
    citations = [c for c in record.get("citations", []) if c in chunks]
    score = AnswerScore(
        question_id=question.id,
        lang=question.lang,
        module=question.module,
        answerable=question.answerable,
        refused=refused,
        refusal_correct=refused != question.answerable,
        cited=bool(citations),
    )
    if question.answerable:
        score.f1, score.gold_recall = (
            (0.0, 0.0) if refused else overlap(text, question.gold_answer or "")
        )
    if refused:
        return score
    expected = "ar" if question.lang == "darija" else question.lang
    detected = detect_lang(CITATION_RE.sub(" ", text), default=None)
    score.lang_match = None if detected is None else detected == expected

    if question.answerable and question.gold_chunk_ids:
        score.citation_hit = bool(set(citations) & set(question.gold_chunk_ids))

    support = [chunks[c] for c in citations or record.get("retrieved_ids", []) if c in chunks]
    if not support:  # B0: no passages to check against
        return score
    if all(c.lang == question.lang for c in support):
        words = content_words(text)
        if words:
            vocabulary = {w for c in support for w in content_words(c.text)}
            score.faithfulness = sum(w in vocabulary for w in words) / len(words)
    numbers = extract_numbers(text)
    if numbers:
        available = {n for c in support for n in extract_numbers(c.text)}
        score.numbers_total = len(numbers)
        score.numbers_supported = sum(n in available for n in numbers)
    return score


# --- aggregation ----------------------------------------------------------------------
def _mean(values: Iterable[float | bool | None]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(scores: Sequence[AnswerScore], with_ci: bool = False) -> dict[str, float | None]:
    answerable = [s for s in scores if s.answerable]
    unanswerable = [s for s in scores if not s.answerable]
    answered = [s for s in scores if not s.refused]
    total_numbers = sum(s.numbers_total for s in scores)
    out: dict[str, float | None] = {
        "n": len(scores),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "refusal_accuracy": _mean(s.refusal_correct for s in scores),
        "correct_refusal_rate": _mean(s.refused for s in unanswerable),
        "false_refusal_rate": _mean(s.refused for s in answerable),
        "f1": _mean(s.f1 for s in answerable),
        "gold_recall": _mean(s.gold_recall for s in answerable),
        "gold_recall_answered": _mean(s.gold_recall for s in answerable if not s.refused),
        "cited_rate": _mean(s.cited for s in answered),
        "lang_match": _mean(s.lang_match for s in answered),
        "citation_hit": _mean(s.citation_hit for s in answerable),
        "faithfulness": _mean(s.faithfulness for s in scores),
        "numeric_fidelity": (
            round(sum(s.numbers_supported for s in scores) / total_numbers, 4)
            if total_numbers
            else None
        ),
        "n_numbers": total_numbers,
    }
    if with_ci:
        from src.eval.retrieval_grid import bootstrap_ci

        for name, values in (
            ("refusal_accuracy", [float(s.refusal_correct) for s in scores]),
            ("gold_recall", [s.gold_recall for s in answerable]),
        ):
            if values:
                low, high = bootstrap_ci(values)
                out[f"{name}_ci_low"], out[f"{name}_ci_high"] = round(low, 4), round(high, 4)
    return out


def evaluate(
    records: Sequence[dict], questions: Sequence[Question], chunks: Sequence[Chunk]
) -> dict:
    """Score every record; a record for an unknown question is an error."""
    by_id = {q.id: q for q in questions}
    unknown = [r["question_id"] for r in records if r["question_id"] not in by_id]
    if unknown:
        raise ValueError(f"Answers for unknown questions: {unknown[:5]}")
    chunk_map = {c.id: c for c in chunks}
    scores = [score_answer(r, by_id[r["question_id"]], chunk_map) for r in records]
    answered_ids = {r["question_id"] for r in records}

    groups: dict[str, dict[str, list[AnswerScore]]] = {"by_lang": {}, "by_module": {}}
    for key, attr in (("by_lang", "lang"), ("by_module", "module")):
        buckets: dict[str, list[AnswerScore]] = defaultdict(list)
        for s in scores:
            buckets[str(getattr(s, attr))].append(s)
        groups[key] = dict(sorted(buckets.items()))

    return {
        "overall": aggregate(scores, with_ci=True),
        "by_lang": {k: aggregate(v, with_ci=True) for k, v in groups["by_lang"].items()},
        "by_module": {k: aggregate(v) for k, v in groups["by_module"].items()},
        "missing_answers": sorted(set(by_id) - answered_ids),
        "per_question": [{**asdict(s), "numeric_fidelity": s.numeric_fidelity} for s in scores],
    }


def save_summary_csv(report: dict, path: str | Path, label: str) -> None:
    rows = [{"system": label, "slice": "overall", **report["overall"]}]
    rows += [{"system": label, "slice": f"lang:{k}", **v} for k, v in report["by_lang"].items()]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_records(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    from src.eval.gold_passages import load_eval_items, resolve_gold
    from src.retrieval.config import chunks_path
    from src.retrieval.corpus import load_chunks

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--answers", type=Path, required=True, help="Answer records JSONL")
    parser.add_argument("--questions", type=Path, nargs="+", help="Default: every question file")
    parser.add_argument("--chunking", choices=["fixed", "structure"], default="structure")
    parser.add_argument("--output", type=Path, help="JSON report")
    parser.add_argument("--csv", type=Path, help="Summary CSV")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from src.common import config

    files = args.questions or sorted((config.DATA_DIR / "eval" / "open_questions").glob("*.jsonl"))
    chunks = load_chunks(chunks_path(args.chunking))
    records = load_records(args.answers)
    wanted = {r["question_id"] for r in records}
    items = [i for f in files for i in load_eval_items(f) if i.question.id in wanted]
    report = evaluate(records, resolve_gold(items, chunks), chunks)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.csv:
        save_summary_csv(report, args.csv, label=args.answers.stem)
    for name, row in [("overall", report["overall"]), *report["by_lang"].items()]:
        shown = {k: v for k, v in row.items() if v is not None and "_ci_" not in k}
        print(name, json.dumps(shown, ensure_ascii=False))


if __name__ == "__main__":
    main()
