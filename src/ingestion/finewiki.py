"""French Wikipedia corpus built from FineWiki, without the full dump.

FineWiki (HuggingFaceFW/finewiki, CC BY-SA 4.0) is an extraction of the August 2025
Wikipedia dumps with markdown headings and the revision id of each article. Only the
parquet row groups holding the requested titles are read over the network, instead of
13 GB. The dataset revision is pinned, so a rebuild gives the same corpus.
"""

from __future__ import annotations

import csv
import re
import threading
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

from src.ingestion.wiki_extract import (
    RawDocument,
    _drop_ignored_sections,
    slugify_title,
)

DATASET = "HuggingFaceFW/finewiki"
REVISION = "8bd13e72e6a002407649b3e898535f42ceb1aeb9"
_SHARDS = f"datasets/{DATASET}@{REVISION}/data/frwiki/000_{{:05d}}.parquet"
N_SHARDS = 6


class Location(NamedTuple):
    """Where an article is stored in the dataset."""

    module: str
    title: str
    shard: int
    row_group: int


class _ShardReader:
    """Thread-safe column reads: parquet handles are not shareable, so one per thread."""

    def __init__(self) -> None:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        self._pq = pq
        self._fs = HfFileSystem()
        self._local = threading.local()
        self.metadata = [self._open(i).metadata for i in range(N_SHARDS)]

    def _open(self, shard: int, metadata=None):
        # The default 5 MB read-ahead would download far more than the columns needed.
        handle = self._fs.open(_SHARDS.format(shard), block_size=2**18)
        return self._pq.ParquetFile(handle, metadata=metadata)

    def read(self, shard: int, row_group: int, columns: list[str]) -> list[dict]:
        files = self._local.__dict__.setdefault("files", {})
        for attempt in range(3):
            try:
                if shard not in files:
                    files[shard] = self._open(shard, self.metadata[shard])
                return files[shard].read_row_group(row_group, columns=columns).to_pylist()
            except OSError:
                files.pop(shard, None)  # dropped connection: reopen and retry
                if attempt == 2:
                    raise
        raise AssertionError("unreachable")


def locate_titles(
    titles_by_module: dict[str, list[str]], workers: int = 8
) -> tuple[list[Location], list[str]]:
    """Scan the title column of every row group. Returns (locations, titles not found).

    Slow (2570 row groups, and Hugging Face may rate-limit): the result is committed as a
    manifest, so this only runs again when the title list changes.
    """
    module_of = {t: m for m, titles in titles_by_module.items() for t in titles}
    reader = _ShardReader()
    groups = [(s, g) for s, md in enumerate(reader.metadata) for g in range(md.num_row_groups)]

    def scan(group: tuple[int, int]) -> list[Location]:
        rows = reader.read(*group, ["title"])
        return [
            Location(module_of[r["title"]], r["title"], *group)
            for r in rows
            if r["title"] in module_of
        ]

    with ThreadPoolExecutor(workers) as pool:
        found = [loc for locs in pool.map(scan, groups) for loc in locs]
    unique = {loc.title: loc for loc in reversed(found)}  # some articles appear twice: keep one
    return sorted(unique.values()), sorted(set(module_of) - set(unique))


def save_manifest(locations: Iterable[Location], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(Location._fields)
        writer.writerows(locations)


def load_manifest(path: str | Path) -> list[Location]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            Location(r["module"], r["title"], int(r["shard"]), int(r["row_group"]))
            for r in csv.DictReader(f, delimiter="\t")
        ]


def to_document(row: dict, module: str) -> RawDocument:
    """Convert a FineWiki row; the leading ``# Title`` line repeats the title."""
    text = re.sub(r"\A#\s+.*\n", "", row["text"].replace("\xa0", " "))
    return RawDocument(
        id=f"wiki:{slugify_title(row['title'])}",
        title=row["title"],
        text=_drop_ignored_sections(text).strip(),
        version=f"rev{row['version']}",
        url=row["url"],
        module=module,
    )


def fetch_documents(
    locations: Iterable[Location],
    workers: int = 8,
    read: Callable[[int, int, list[str]], list[dict]] | None = None,
) -> Iterator[RawDocument]:
    """Download the located articles."""
    by_group: dict[tuple[int, int], dict[str, str]] = defaultdict(dict)
    for loc in locations:
        by_group[(loc.shard, loc.row_group)][loc.title] = loc.module
    read = read or _ShardReader().read

    def fetch(group: tuple[int, int]) -> list[RawDocument]:
        wanted = by_group[group]
        rows = read(*group, ["title", "url", "version", "text"])
        # Some articles are duplicated inside a row group: keep the latest revision.
        latest = {r["title"]: r for r in sorted(rows, key=lambda r: r["version"])}
        missing = set(wanted) - set(latest)
        if missing:
            raise ValueError(f"Manifest out of date for row group {group}: {sorted(missing)}")
        return [to_document(latest[title], module) for title, module in wanted.items()]

    with ThreadPoolExecutor(workers) as pool:
        for docs in pool.map(fetch, sorted(by_group)):
            yield from docs
