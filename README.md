# Résidanat RAG Assistant

Multilingual (FR/AR/EN) RAG study assistant for the Tunisian résidanat: short answers with
citations to the source passages, or an explicit refusal when the sources do not cover the
question. **Research prototype for exam revision, not medical advice.**

Rihem Ben Tekaya and Hiba Ibraham, École Polytechnique de Sousse. Supervisor: Dr. Nizar Omheni.

## Setup

Python 3.10+. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,retrieval,generation,app]"
python -m pytest -q
```

Generation needs [Ollama](https://ollama.com) with `ollama pull llama3.1:8b`. To use another
model, copy `.env.example` to `.env` and set `LLM_MODEL`.

## Reproduce the retrieval results

```bash
make reproduce        # or: bash scripts/reproduce_all.sh
```

| Step | Command | Output |
|---|---|---|
| Corpus and chunks | `python -m scripts.build_wiki_corpus` | `data/processed/` (not versioned) |
| Question files check | `python -m scripts.validate_questions data/eval/open_questions/*.jsonl` | |
| Grid on dev | `python -m scripts.run_retrieval_grid` | `results/retrieval/dev_grid.csv`, `configs/retrieval/final.yaml` |

The test split is used once, after the `v0.9-eval` tag: `python -m scripts.run_retrieval_test --confirm`.

## Run the assistant

```bash
python -m uvicorn app.backend.main:app --port 8000
```

Web interface: <http://localhost:8000>. API documentation: <http://localhost:8000/docs>. Contract: [docs/api.md](docs/api.md).

## Layout

| Path | Content |
|---|---|
| `src/ingestion/`, `src/chunking/` | corpus extraction, fixed-size and structure-aware chunking |
| `src/retrieval/` | BM25, dense, hybrid (RRF), cross-encoder reranker |
| `src/generation/` | LLM client, grounded prompts, RAG pipeline, MCQ mode |
| `src/eval/` | retrieval metrics, grid, gold passages, leakage check |
| `src/crosslingual/` | Arabic normalisation, query translation |
| `src/mcq/` | MediQAl loader, multiple-choice systems |
| `app/backend/`, `app/frontend/` | FastAPI backend and web interface |
| `configs/retrieval/` | corpus manifest, grid, selected configuration |
| `data/eval/open_questions/` | evaluation questions ([format](data/eval/README.md)) |

## Data and licences

The corpus comes from French Wikipedia (CC BY-SA 4.0) through
[FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki). See [docs/licences.md](docs/licences.md).
