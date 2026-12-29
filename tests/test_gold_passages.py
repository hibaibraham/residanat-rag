import json

import pytest

from src.common.schemas import Chunk
from src.eval.gold_passages import load_eval_items, resolve_gold

QUOTE = "le salbutamol, par voie inhalée"


def chunk(cid: str, text: str) -> Chunk:
    return Chunk(id=cid, text=text, source="wikipedia_fr", doc_title="t")


def write(tmp_path, **changes):
    record = {
        "id": "q1",
        "text": "Quel traitement ?",
        "lang": "fr",
        "type": "open",
        "gold_passage": {"doc_id": "wiki:Asthme", "quote": QUOTE},
        **changes,
    }
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({k: v for k, v in record.items() if v is not None}), "utf-8")
    return path


def test_quote_resolves_to_every_chunk_containing_it(tmp_path):
    items = load_eval_items(write(tmp_path))
    chunks = [
        chunk("wiki:Asthme#1", "Définition."),
        chunk("wiki:Asthme#2", "On donne le  Salbutamol\npar voie inhalée."),
        chunk("wiki:Asthme#3", "Le salbutamol par voie inhalée agit vite."),
        chunk("wiki:Autre#1", "Le salbutamol par voie inhalée."),
    ]
    assert resolve_gold(items, chunks)[0].gold_chunk_ids == ["wiki:Asthme#2", "wiki:Asthme#3"]


def test_missing_quote_is_an_error(tmp_path):
    items = load_eval_items(write(tmp_path))
    with pytest.raises(ValueError, match="q1"):
        resolve_gold(items, [chunk("wiki:Asthme#1", "Le salbutamol par voies inhalées.")])


def test_answerable_question_needs_a_passage(tmp_path):
    with pytest.raises(ValueError, match="without gold_passage"):
        load_eval_items(write(tmp_path, gold_passage=None))


def test_unanswerable_question_has_no_gold(tmp_path):
    items = load_eval_items(write(tmp_path, gold_passage=None, answerable=False))
    assert resolve_gold(items, [])[0].gold_chunk_ids == []


def test_split_filter(tmp_path):
    path = write(tmp_path, split="test")
    assert load_eval_items(path, "dev") == []
    assert len(load_eval_items(path, "test")) == 1
