"""API contract tests with a fake retriever and a fake LLM (no model, no network)."""

import pytest
from fastapi.testclient import TestClient

from app.backend.main import create_app
from src.common.schemas import Chunk
from src.generation.llm_client import LLMError, LLMResponse
from src.generation.rag_answer import RAGPipeline
from src.retrieval.bm25 import BM25Retriever

CHUNKS = [
    Chunk(
        id="wiki:Asthme#1",
        text="Le salbutamol inhalé est le traitement de la crise d'asthme.",
        source="wikipedia_fr",
        doc_title="Asthme",
        section="Traitement",
        url="https://fr.wikipedia.org/wiki/Asthme",
    )
]


class FakeLLM:
    model = "fake"

    def __init__(self, text: str = "", error: bool = False):
        self.text, self.error = text, error

    def generate(self, system: str, user: str, **kw) -> LLMResponse:
        if self.error:
            raise LLMError("secret internal detail")
        return LLMResponse(text=self.text, model="fake", latency_s=0.0)


@pytest.fixture
def client_for():
    clients = []

    def make(llm: FakeLLM) -> TestClient:
        client = TestClient(create_app(lambda: RAGPipeline(BM25Retriever(CHUNKS), llm)))
        client.__enter__()  # runs the startup code
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


def test_ask_returns_answer_with_cited_source(client_for):
    client = client_for(FakeLLM("Le salbutamol inhalé [wiki:Asthme#1]."))
    body = client.post("/ask", json={"question": "Traitement de la crise d'asthme ?"}).json()
    assert body["refused"] is False
    assert body["citations"] == ["wiki:Asthme#1"]
    assert body["sources"][0]["cited"] is True
    assert body["sources"][0]["section"] == "Traitement"
    assert "avis médical" in body["disclaimer"]


def test_ask_out_of_corpus_is_refused_in_question_language(client_for):
    client = client_for(FakeLLM("unused"))
    body = client.post("/ask", json={"question": "xyzzy", "lang": "en"}).json()
    assert body["refused"] is True
    assert body["refusal_reason"] == "no_context"
    assert body["sources"] == []
    assert body["answer"].startswith("The available sources")


def test_mcq_returns_selected_options(client_for):
    client = client_for(FakeLLM('{"answer": ["A"], "justification": "ok [wiki:Asthme#1]"}'))
    payload = {"question": "Crise d'asthme ?", "options": {"A": "Salbutamol", "B": "Aspirine"}}
    body = client.post("/mcq", json=payload).json()
    assert body["selected_options"] == ["A"]
    assert body["citations"] == ["wiki:Asthme#1"]


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/ask", {"question": "   "}),
        ("/ask", {"question": "ok", "lang": "de"}),
        ("/mcq", {"question": "ok", "options": {"A": "seule"}}),
        ("/mcq", {"question": "ok", "options": {"A": "x", "Z": "y"}}),
    ],
)
def test_invalid_input_is_rejected(client_for, path, payload):
    assert client_for(FakeLLM()).post(path, json=payload).status_code == 422


def test_llm_failure_gives_503_without_internal_details(client_for):
    response = client_for(FakeLLM(error=True)).post("/ask", json={"question": "asthme"})
    assert response.status_code == 503
    assert "secret" not in response.text


def test_frontend_is_served_with_its_assets(client_for):
    client = client_for(FakeLLM())
    assert 'id="question"' in client.get("/").text
    for asset in ("app.js", "style.css"):
        assert client.get(f"/{asset}").status_code == 200


def test_health(client_for):
    assert client_for(FakeLLM()).get("/health").json() == {"status": "ok", "model": "fake"}
