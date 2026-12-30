"""MediQAl (Bazoge et al., 2025; CC BY 4.0) exam MCQ, mapped to the résidanat modules.

Two configurations: ``mcqu`` (one correct option) and ``mcqm`` (one or several). Dev items
come from MediQAl's validation split and test items from its test split, so the two never
overlap. Only the subjects of our corpus modules are kept, and each module is sampled
deterministically (smallest SHA-256 of the id first), as for the open questions.

python -m src.mcq.mediqal_loader --n-per-module 6     # writes data/eval/mediqal/dev.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.common import config
from src.common.schemas import Question

DATASET = "ANR-MALADES/MediQAl"
REVISION = "5af34948a74c7b8807c476204a21149ffb00ea2c"
RAW_DIR = config.RAW_DIR / "mediqal"
EVAL_DIR = config.DATA_DIR / "eval" / "mediqal"

Kind = Literal["mcqu", "mcqm"]
OPTIONS = "ABCDE"

# MediQAl subject -> module of our corpus (configs/retrieval/corpus_titles.yaml).
# MediQAl has no emergency-medicine subject, so urgences_reanimation has no MCQ.
SUBJECT_TO_MODULE = {
    "Cardiology": "cardiologie",
    "Hematology": "hematologie",
    "Nephro-Urology": "nephrologie",
    "Pediatrics": "pediatrie",
    "Infectious Diseases": "infectiologie",
    "Neurology": "neurologie",
    "Endocrinology and Metabolism": "endocrinologie",
}
SPLIT_FILES = {"dev": "validation", "test": "test"}


class MCQItem(BaseModel):
    """A shared ``Question`` plus the MediQAl fields the evaluation breaks results down by."""

    question: Question
    kind: Kind
    question_type: str  # "Understanding" or "Reasoning"
    subject: str


def download(kind: Kind, split: str, raw_dir: Path = RAW_DIR) -> Path:
    """Fetch one file of the pinned dataset revision (a few MB)."""
    from huggingface_hub import hf_hub_download

    filename = f"{kind}/{SPLIT_FILES[split]}.json"
    path = hf_hub_download(
        DATASET, filename, repo_type="dataset", revision=REVISION, local_dir=raw_dir
    )
    return Path(path)


def read_rows(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except ValueError:  # JSON Lines
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    return data if isinstance(data, list) else next(iter(data.values()))


def to_item(row: dict, kind: Kind, split: str) -> MCQItem | None:
    """None for subjects outside our modules or rows without a valid answer key."""
    module = SUBJECT_TO_MODULE.get(row["medical_subject"])
    if module is None:
        return None
    options = {
        k: row[f"answer_{k.lower()}"].strip() for k in OPTIONS if row.get(f"answer_{k.lower()}")
    }
    gold = sorted({a.strip().upper() for a in row["correct_answers"].split(",") if a.strip()})
    if not gold or not set(gold) <= set(options):
        return None
    case = (row.get("clinical_case") or "").strip()
    text = f"{case}\n\n{row['question'].strip()}" if case else row["question"].strip()
    question = Question(
        id=f"mediqal-{kind}-{row['id']}",
        text=text,
        lang="fr",
        type="mcq",
        options=options,
        gold_options=gold,
        module=module,
        split=split,
    )
    return MCQItem(
        question=question,
        kind=kind,
        question_type=row["question_type"],
        subject=row["medical_subject"],
    )


def sample(items: Iterable[MCQItem], n_per_module: int) -> list[MCQItem]:
    """The ``n_per_module`` items of each (module, kind) with the smallest hashed id."""
    groups: dict[tuple[str, str], list[MCQItem]] = defaultdict(list)
    for item in items:
        groups[(item.question.module, item.kind)].append(item)

    def key(item: MCQItem) -> str:
        return hashlib.sha256(item.question.id.encode()).hexdigest()

    picked = [
        i for _, group in sorted(groups.items()) for i in sorted(group, key=key)[:n_per_module]
    ]
    return sorted(picked, key=lambda i: i.question.id)


def build(split: str, n_per_module: int, raw_dir: Path = RAW_DIR) -> list[MCQItem]:
    items = []
    for kind in ("mcqu", "mcqm"):
        rows = read_rows(download(kind, split, raw_dir))
        items += [i for row in rows if (i := to_item(row, kind, split)) is not None]
    return sample(items, n_per_module)


def save_items(items: Iterable[MCQItem], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")
            n += 1
    return n


def load_items(path: Path, kind: Kind | None = None) -> list[MCQItem]:
    with open(path, encoding="utf-8") as f:
        items = [MCQItem.model_validate_json(line) for line in f if line.strip()]
    return [i for i in items if kind in (None, i.kind)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=list(SPLIT_FILES), default="dev")
    parser.add_argument("--n-per-module", type=int, default=6, help="Per module and per kind")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    items = build(args.split, args.n_per_module)
    path = EVAL_DIR / f"{args.split}.jsonl"
    print(f"{save_items(items, path)} MCQ written to {path}")
    print(Counter((i.question.module, i.kind) for i in items))


if __name__ == "__main__":
    main()
