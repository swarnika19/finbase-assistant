"""Hybrid retrieval: ChromaDB (MiniLM) + BM25, fused by reciprocal rank."""
import hashlib, logging, re
from pathlib import Path
from rank_bm25 import BM25Okapi
from .ingest import load_chunks

STORE = Path(__file__).resolve().parent.parent / "vector_store"
STOP = set("a an the is are am i my me do does can what how when which of for to in on and or if with "
           "any there it be you your get much many will about from at by after before offer provide "
           "finbase please tell long early take happen work need".split())

def terms(s):
    s = re.sub(r"(?<=\d),(?=\d)", "", s.lower())
    s = re.sub(r"\bfds?\b", "fixed deposit", s)
    return [w.rstrip("s") if len(w) > 3 else w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP]

class Retriever:
    def __init__(self, chunks=None, vectors=True):
        self.chunks = chunks or load_chunks()
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([terms(c["section"] + " " + c["text"]) for c in self.chunks])
        self.vocab = frozenset(w for c in self.chunks for w in terms(c["section"] + " " + c["text"]))
        self.col = None
        if vectors:
            try:
                self._index()
            except Exception as e:
                self.col = None
                logging.warning("Vector search unavailable, using BM25 only: %s", e)

    def _index(self):
        import chromadb
        digest = hashlib.md5("".join(c["id"] + c["text"] for c in self.chunks).encode()).hexdigest()[:12]
        db = chromadb.PersistentClient(path=str(STORE))
        col = db.get_or_create_collection(f"kb-{digest}", metadata={"hnsw:space": "cosine"})
        if col.count() != len(self.chunks):
            col.upsert(ids=[c["id"] for c in self.chunks], documents=[c["text"] for c in self.chunks])
        self.col = col

    def search(self, query, k=4):
        q = terms(query)
        scores = self.bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:15]
        fused = {self.chunks[i]["id"]: 1 / (60 + r) for r, i in enumerate(order) if scores[i] > 0}
        sims = {}
        if self.col:
            res = self.col.query(query_texts=[query], n_results=15)
            for r, (i, d) in enumerate(zip(res["ids"][0], res["distances"][0])):
                sims[i] = 1 - d
                fused[i] = fused.get(i, 0) + 1 / (60 + r)
        hits = []
        for i in sorted(fused, key=fused.get, reverse=True)[:k]:
            c = self.by_id[i]
            found = set(terms(c["section"] + " " + c["text"]))
            cover = len(set(q) & found) / max(len(set(q)), 1)
            hits.append({**c, "coverage": cover, "similarity": sims.get(i, 0.0)})
        return hits

def relevant(hits):
    return any(h["coverage"] >= 0.5 or h["similarity"] >= 0.45 for h in hits)
