"""R18: single run on the test split, after the v0.9-eval freeze.

python -m scripts.run_retrieval_test --confirm

Every retriever is scored with the chunking selected on dev, which gives the ablation
table. Retrieval is deterministic, so one run replaces the "several seeds" of the plan.
"""

import argparse
import sys

import yaml

from src.common import config
from src.eval.retrieval_grid import load_grid, run_grid, write_csv
from src.retrieval.config import FINAL_CONFIG

OUT = config.ROOT / "results" / "retrieval" / "test_results.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true", help="The code is frozen (v0.9-eval)")
    if not parser.parse_args().confirm:
        sys.exit("The test split is used once, after the v0.9-eval tag. Add --confirm to run.")
    if OUT.exists():
        sys.exit(f"{OUT} already exists: the test split has already been used.")

    grid = load_grid(config.ROOT / "configs" / "retrieval" / "grid.yaml")
    final = yaml.safe_load(FINAL_CONFIG.read_text(encoding="utf-8"))
    summary, details = run_grid(grid.model_copy(update={"chunkings": [final["chunking"]]}), "test")
    write_csv(details, OUT.with_name("test_per_question.csv"))
    write_csv(summary, OUT)
    print(f"Test results written to {OUT}")


if __name__ == "__main__":
    main()
