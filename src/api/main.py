import json
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.generation.pipeline import ask

METADATA = Path("data/metadata.json")
LOG_FILE = Path("data/query_log.jsonl")
_lock = threading.Lock()  # Qdrant local mode and the models handle one request at a time


class AskRequest(BaseModel):
    question: str = Field(max_length=1000)
    year_min: int | None = None
    year_max: int | None = None
    paper_id: str | None = None


@asynccontextmanager
async def lifespan(app):
    try:
        from src.retrieval.rerank import search_rerank

        search_rerank("warm up", k=1)  # loads the retrieval models once at startup
    except Exception as error:
        print(f"Warm-up failed: {error}")
    yield
    try:
        from src.retrieval.search import close

        close()
    except Exception:
        pass


app = FastAPI(title="RAG Research Assistant", lifespan=lifespan)


def _log(result):
    LOG_FILE.parent.mkdir(exist_ok=True)
    entry = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": result.question,
        "status": result.status,
        "latency_s": round(result.latency_s, 1),
        "cited": result.cited,
    }
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/papers")
def papers():
    if not METADATA.exists():
        return []
    items = json.loads(METADATA.read_text(encoding="utf-8"))
    rows = [{"id": p["id"], "title": p["title"], "year": p["year"]} for p in items]
    return sorted(rows, key=lambda p: (p["year"] or 0, p["title"]))


@app.post("/ask")
def ask_endpoint(request: AskRequest):
    filters = {
        key: value
        for key, value in {
            "year_min": request.year_min,
            "year_max": request.year_max,
            "paper_id": request.paper_id,
        }.items()
        if value is not None
    }
    with _lock:
        result = ask(request.question, **filters)
    _log(result)
    return asdict(result)