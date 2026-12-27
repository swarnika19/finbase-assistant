import re, uuid
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from . import llm
from .retriever import Retriever, relevant

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
app = FastAPI(title="FinBase Customer Support Assistant")
HISTORY: dict[str, list] = {}   # in memory; cleared on restart

@lru_cache
def retriever():
    return Retriever()

class Chat(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    conversation_id: str | None = None

def standalone(q, history):
    """Rewrite a follow-up. History only shapes the query, never supplies facts."""
    if not history:
        return q
    if llm.provider():
        try:
            return llm.call("Rewrite the last question as a standalone question using the earlier questions. "
                            "If it already stands alone, return it unchanged. Output only the question.",
                            "Earlier:\n" + "\n".join(history[-3:]) + f"\nLast: {q}")
        except Exception:
            pass
    if re.match(r"(?i)\s*(and\b|what about|how about|what if)", q) or re.search(r"(?i)\b(it|that|those)\b", q):
        return f"{history[-1]} {q}"
    return q

@app.post("/api/chat")
def chat(req: Chat):
    cid = req.conversation_id or uuid.uuid4().hex
    history = HISTORY.setdefault(cid, [])
    query = standalone(req.question.strip(), history)
    hits = retriever().search(query)
    text, used, mode = (llm.answer(query, hits, retriever().vocab) if relevant(hits)
                        else (llm.NOT_FOUND, [], "retrieval-gate"))
    history.append(query)
    sources = [{"ref": h.get("ref", i), "document": h["source"], "section": h["section"], "page": h["page"],
                "category": h["category"], "excerpt": h["text"][:500]} for i, h in enumerate(used, 1)]
    return {"answer": text, "sources": sources, "grounded": bool(sources), "mode": mode,
            "conversation_id": cid}

@app.get("/api/health")
def health():
    r = retriever()
    return {"chunks": len(r.chunks), "vector_search": r.col is not None, "llm": llm.provider() or "none"}

@app.get("/data/{name}")
def pdf(name: str):
    if not re.fullmatch(r"sample_[1-6]\.pdf", name):
        return FileResponse(ROOT / "static" / "index.html", status_code=404)
    return FileResponse(ROOT / "data" / name, media_type="application/pdf")

@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")
