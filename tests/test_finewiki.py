import pytest

from src.ingestion.finewiki import (
    Location,
    fetch_documents,
    load_manifest,
    save_manifest,
    to_document,
)

ROW = {
    "title": "Accident vasculaire cérébral",
    "url": "https://fr.wikipedia.org/wiki/AVC",
    "version": 42,
    "text": "# Accident vasculaire cérébral\nUn AVC.\n\n## Signes\nDéficit.\n\n## Références\nXyz",
}


def test_to_document_keeps_headings_and_drops_references():
    doc = to_document(ROW, "neurologie")
    assert doc.id == "wiki:Accident_vasculaire_cérébral"
    assert doc.text == "Un AVC.\n\n## Signes\nDéficit."
    assert (doc.version, doc.module) == ("rev42", "neurologie")


def test_fetch_reads_each_row_group_once_and_keeps_requested_titles():
    calls = []

    def read(shard, group, columns):
        calls.append((shard, group))
        return [ROW, {**ROW, "title": "Autre"}]

    docs = list(fetch_documents([Location("neurologie", ROW["title"], 1, 7)], read=read))
    assert [d.title for d in docs] == [ROW["title"]]
    assert calls == [(1, 7)]


def test_fetch_detects_an_outdated_manifest():
    with pytest.raises(ValueError, match="out of date"):
        list(fetch_documents([Location("m", "Absent", 0, 0)], read=lambda *a: [ROW]))


def test_duplicated_article_keeps_the_latest_revision():
    rows = [ROW, {**ROW, "version": 41}]
    docs = list(fetch_documents([Location("m", ROW["title"], 0, 0)], read=lambda *a: rows))
    assert [d.version for d in docs] == ["rev42"]


def test_manifest_round_trip(tmp_path):
    locations = [Location("neurologie", "Épilepsie", 0, 3)]
    save_manifest(locations, tmp_path / "m.tsv")
    assert load_manifest(tmp_path / "m.tsv") == locations
