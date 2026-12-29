"""R5: build the Wikipedia corpus and both chunkings from the committed manifest.

python -m scripts.build_wiki_corpus            # download the articles of the manifest
python -m scripts.build_wiki_corpus --locate   # refresh it after editing corpus_titles.yaml
"""

import argparse

import yaml

from src.chunking import save_chunks
from src.chunking.fixed import chunk_documents_fixed
from src.chunking.structure import chunk_documents_structure
from src.common import config
from src.ingestion.finewiki import fetch_documents, load_manifest, locate_titles, save_manifest
from src.ingestion.wiki_extract import coverage_report, save_documents
from src.retrieval.config import chunks_path

CONFIG_DIR = config.ROOT / "configs" / "retrieval"
MANIFEST = CONFIG_DIR / "corpus_manifest.tsv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locate", action="store_true", help="Rebuild the manifest (slow)")
    if parser.parse_args().locate:
        titles = yaml.safe_load((CONFIG_DIR / "corpus_titles.yaml").read_text(encoding="utf-8"))
        locations, missing = locate_titles(titles)
        save_manifest(locations, MANIFEST)
        print(f"Located {len(locations)} articles, not found: {missing}")

    docs = sorted(fetch_documents(load_manifest(MANIFEST)), key=lambda d: d.id)
    save_documents(docs, config.PROCESSED_DIR / "wiki_docs.jsonl")
    n_fixed = save_chunks(chunk_documents_fixed(docs), chunks_path("fixed"))
    n_structure = save_chunks(chunk_documents_structure(docs), chunks_path("structure"))
    print(f"{len(docs)} articles, {n_fixed} fixed chunks, {n_structure} structure chunks")
    for module, count in coverage_report(docs).items():
        print(f"  {module}: {count}")


if __name__ == "__main__":
    main()
