#!/usr/bin/env bash
# R21: rebuild the corpus and the dev retrieval results from a fresh clone.
# The test split is never touched here: see scripts/run_retrieval_test.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PYTHON="${PYTHON:-python}"

"$PYTHON" -m scripts.build_wiki_corpus
"$PYTHON" -m scripts.validate_questions data/eval/open_questions/*.jsonl
"$PYTHON" -m scripts.run_retrieval_grid
