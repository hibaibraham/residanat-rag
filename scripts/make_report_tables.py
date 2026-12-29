"""Generate the LaTeX tables of the retrieval section from the result CSV files.

python -m scripts.make_report_tables          # dev
python -m scripts.make_report_tables test     # after the single test run
"""

import csv
import random
import sys
from collections import defaultdict

from src.common import config

RESULTS = config.ROOT / "results" / "retrieval"
TABLES = config.ROOT / "report" / "tables"
NAMES = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid", "hybrid_rerank": "Hybrid + rerank"}
LANGS = ["fr", "en", "ar"]
# (chunking, retriever) compared with the selected configuration.
SELECTED = ("structure", "hybrid_rerank")


def read(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summary_table(rows: list[dict]) -> str:
    cells = {(r["chunking"], r["retriever"], r["lang"]): r for r in rows}
    lines = [
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{MRR@10} & \multicolumn{4}{c}{Hit@5} \\",
        r"Chunking & Retriever & FR & EN & AR & Mean & FR & EN & AR & Mean \\",
        r"\midrule",
    ]
    for chunking, name in dict.fromkeys((r["chunking"], r["retriever"]) for r in rows):
        values = []
        for metric in ("mrr@10", "hit@5"):
            v = [float(cells[chunking, name, lang][metric]) for lang in LANGS]
            values += [f"{x:.2f}" for x in (*v, sum(v) / len(v))]
        lines.append(" & ".join([chunking.capitalize(), NAMES[name], *values]) + r" \\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def paired_differences(details: list[dict], n: int = 5000) -> list[tuple[str, float, float, float]]:
    """MRR gain of the selected system, resampling questions (3 languages kept together)."""
    scores: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in details:
        qid = r["question_id"].rsplit("-", 1)[0]
        scores[r["chunking"], r["retriever"]][qid].append(float(r["mrr"]))
    mean = {k: {q: sum(v) / len(v) for q, v in qs.items()} for k, qs in scores.items()}
    out = []
    for other in mean:
        if other == SELECTED:
            continue
        diff = [mean[SELECTED][q] - mean[other][q] for q in mean[SELECTED]]
        rng = random.Random(config.SEED)
        boot = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(n))
        label = f"{other[0].capitalize()}, {NAMES[other[1]]}"
        low, high = boot[int(0.025 * n)], boot[int(0.975 * n) - 1]
        out.append((label, sum(diff) / len(diff), low, high))
    return out


def differences_table(rows: list[tuple[str, float, float, float]]) -> str:
    lines = [
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Compared with & $\Delta$MRR@10 & 95\% CI \\",
        r"\midrule",
        *(rf"{name} & ${d:+.2f}$ & $[{low:+.2f}, {high:+.2f}]$ \\" for name, d, low, high in rows),
    ]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    summary = read("dev_grid.csv" if split == "dev" else "test_results.csv")
    diffs = differences_table(paired_differences(read(f"{split}_per_question.csv")))
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, text in (("retrieval", summary_table(summary)), ("differences", diffs)):
        (TABLES / f"{name}_{split}.tex").write_text(text, encoding="utf-8", newline="\n")
        print(text)


if __name__ == "__main__":
    main()
