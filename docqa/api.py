"""FastAPI backend and web UI.   uvicorn docqa.api:app --reload"""
from __future__ import annotations
import threading
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .config import Settings
from .loaders import SUPPORTED
from .pipeline import DocQA
from .retrieve import STRATEGIES

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 10 * 1024 * 1024

app = FastAPI(title="grounded-docqa", version="1.0.0")
_lock = threading.Lock()
_state: dict = {}


def qa() -> DocQA:
    with _lock:
        if "qa" not in _state:
            s = Settings.from_env()
            _state["qa"] = DocQA(s)
            _state["qa"].llm.check_model()
        return _state["qa"]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    strategy: str = "hybrid"


@app.get("/api/health")
def health():
    q = qa()
    return {"model": q.llm.model, "embeddings": q.embedder.name, "chunks": len(q.chunks),
            "mode": "live" if q.s.has_key else "offline demo (no API key: extractive stand-in, not an LLM)",
            "strategies": list(STRATEGIES) + ["no_rag"]}


@app.get("/api/documents")
def documents():
    counts: dict = {}
    for c in qa().chunks:
        counts[c.doc] = counts.get(c.doc, 0) + 1
    return [{"doc": d, "chunks": n} for d, n in sorted(counts.items())]


@app.post("/api/ask")
def ask(body: AskIn):
    if body.strategy not in STRATEGIES + ("no_rag",):
        raise HTTPException(400, f"strategy must be one of {STRATEGIES + ('no_rag',)}")
    return qa().ask(body.question.strip(), body.strategy).as_dict()


@app.post("/api/search")
def search(body: AskIn):
    queries, passages = qa().search(body.question.strip(), body.strategy if body.strategy in STRATEGIES else "hybrid")
    return {"queries": queries, "passages": [p.as_dict() for p in passages]}


@app.post("/api/upload")
async def upload(file: UploadFile):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, f"Supported types: {', '.join(sorted(SUPPORTED))}")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File larger than 10 MB")
    folder = Path(qa().s.docs_dir)
    (folder / name).write_bytes(data)
    with _lock:
        _state["qa"] = DocQA(_state["qa"].s, llm=_state["qa"].llm)      # re-index
    return {"added": name, "chunks": len(_state["qa"].chunks)}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
