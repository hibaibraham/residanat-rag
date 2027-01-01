"""FastAPI backend.

uvicorn app.backend.main:app --port 8000
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.backend.routes import router
from src.common import config
from src.generation.llm_client import LLMClient
from src.generation.rag_answer import RAGPipeline

FRONTEND_DIR = config.ROOT / "app" / "frontend"


def default_pipeline() -> RAGPipeline:
    """Retriever selected on dev. English and Arabic questions are translated into French
    before the search, the best cross-lingual strategy for Arabic on dev."""
    from src.crosslingual.retriever import CrossLingualRetriever
    from src.crosslingual.translate import QueryTranslator
    from src.retrieval.config import load_retriever

    llm = LLMClient()
    return RAGPipeline(CrossLingualRetriever(load_retriever(), QueryTranslator(llm)), llm)


def create_app(pipeline_factory: Callable[[], RAGPipeline] = default_pipeline) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = pipeline_factory()  # models are loaded once, at startup
        yield

    app = FastAPI(title="Résidanat RAG Assistant", version="0.1.0", lifespan=lifespan)
    # The frontend may be opened from another local port during development.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True))
    return app


app = create_app()
