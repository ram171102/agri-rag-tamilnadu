"""FastAPI service.

  GET  /health   service status
  POST /search   retrieval + reranking only (fast)
  POST /ask      retrieval + local LLM answer with citations (slow on CPU)

Run from the repo root:  uvicorn src.api:app --port 8000
"""
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generate import Answerer, to_source
from src.retrieve import RerankedRetriever

state = {}


@asynccontextmanager
async def lifespan(app):
    retriever = RerankedRetriever()  # loads models once at startup
    state["retriever"] = retriever
    state["answerer"] = Answerer(retriever=retriever)
    yield
    state.clear()


app = FastAPI(title="Agri RAG", version="0.1", lifespan=lifespan)


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(state["retriever"].chunks)}


@app.post("/search")
def search(q: Query):
    t0 = time.perf_counter()
    hits = state["retriever"].search(q.question, k=q.k)
    return {
        "question": q.question,
        "seconds": round(time.perf_counter() - t0, 2),
        "sources": [to_source(h) for h in hits],
    }


@app.post("/ask")
def ask(q: Query):
    t0 = time.perf_counter()
    try:
        result = state["answerer"].answer(q.question, k=q.k)
    except RuntimeError as e:  # Ollama not reachable
        raise HTTPException(status_code=503, detail=str(e))
    result["seconds"] = round(time.perf_counter() - t0, 1)
    return result