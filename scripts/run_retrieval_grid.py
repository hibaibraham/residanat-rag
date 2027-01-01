"""R16: run the retrieval grid on the dev split and save the selected configuration.

python -m scripts.run_retrieval_grid
"""

from pathlib import Path

import yaml

from src.common import config
from src.eval.retrieval_grid import load_grid, macro_mrr, run_grid, write_csv
from src.retrieval.config import FINAL_CONFIG

OUT = config.ROOT / "results" / "retrieval"
# Below this MRR gap the two chunkings are tied (the 95% interval of their difference is about
# +/- 0.1). Structure-aware chunks are then preferred: they give the section shown in citations.
TIE_MARGIN = 0.02


def select(ranking: dict[tuple[str, str], float]) -> tuple[str, str]:
    """Best mean MRR, except that a tied structure-aware version of the same retriever wins."""
    best = next(iter(ranking))
    structured = ("structure", best[1])
    return structured if ranking[best] - ranking.get(structured, 0.0) < TIE_MARGIN else best


def main() -> None:
    grid = load_grid(config.ROOT / "configs" / "retrieval" / "grid.yaml")
    summary, details = run_grid(grid, split="dev")
    write_csv(summary, OUT / "dev_grid.csv")
    write_csv(details, OUT / "dev_per_question.csv")

    ranking = macro_mrr(summary)
    print("MRR@10 averaged over languages (dev):")
    for (chunking, retriever), score in ranking.items():
        print(f"  {score:.3f}  {chunking:<10} {retriever}")

    chunking, retriever = select(ranking)
    final = {"chunking": chunking, "retriever": retriever, **grid.params.model_dump()}
    header = "# Written by scripts/run_retrieval_grid.py: best config on dev. Do not edit.\n"
    Path(FINAL_CONFIG).write_text(
        header + yaml.safe_dump(final, sort_keys=False), encoding="utf-8", newline="\n"
    )
    print(f"Selected: {chunking} + {retriever} -> {FINAL_CONFIG.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
