"""FastAPI server for Tugas 3 Modern Information Retrieval prototype."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.engine import ModernIREngine

ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = Path(__file__).resolve().parent / "static"
QUERIES_CSV = ROOT / "evaluation" / "queries.csv"
EVAL_JSON = ROOT / "evaluation" / "results" / "eval_payload.json"

_state: dict = {"engine": None}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine = ModernIREngine()
    if engine.semantic.embeddings is None:
        raise RuntimeError(
            "Document embeddings not found. Run `python run_pipeline.py` before starting the web app."
        )
    # Warm up query encoder once so first UI query is fast
    _ = engine.semantic.encode_query("musik Indonesia")
    _state["engine"] = engine
    yield
    _state["engine"] = None


app = FastAPI(
    title="ANTARA Musik Indonesia — Modern IR Search Engine",
    version="3.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def get_engine() -> ModernIREngine:
    engine = _state.get("engine")
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine is initializing.")
    return engine


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/stats")
def api_stats():
    engine = get_engine()
    samples = []
    if QUERIES_CSV.exists():
        qdf = pd.read_csv(QUERIES_CSV, keep_default_na=False)
        samples = qdf[["query_id", "category", "query", "relevance_criteria"]].to_dict(orient="records")
    return {
        "engine": engine.stats(),
        "sample_queries": samples,
    }


@app.get("/api/search")
def api_search(
    q: str = Query(..., min_length=1, max_length=300),
    model: str = Query("hybrid", pattern="^(tfidf|bm25|semantic|hybrid)$"),
    top_k: int = Query(10, ge=1, le=30),
):
    engine = get_engine()
    results, latency_ms = engine.search(q, model=model, top_k=top_k)
    return {
        "query": q,
        "model": model,
        "top_k": top_k,
        "latency_ms": latency_ms,
        "total": len(results),
        "results": results,
    }


@app.get("/api/compare")
def api_compare(
    q: str = Query(..., min_length=1, max_length=300),
    top_k: int = Query(5, ge=1, le=15),
):
    engine = get_engine()
    return engine.compare(q, top_k=top_k)


@app.get("/api/doc/{doc_id}")
def api_doc(doc_id: str):
    engine = get_engine()
    doc = engine.doc_by_id.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    return {
        "doc_id": doc["doc_id"],
        "title": doc["title"],
        "url": doc["url"],
        "publication_date": doc.get("publication_date", ""),
        "author": doc.get("author", ""),
        "crawl_date": doc.get("crawl_date", ""),
        "content": doc["content"],
    }


@app.get("/api/eval")
def api_eval():
    if not EVAL_JSON.exists():
        return {"available": False, "message": "Jalankan `python -m evaluation.evaluate` terlebih dahulu."}
    data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    return {"available": True, **data}
