"""Hybrid retrieval: BM25 + dense vectors fused with Reciprocal Rank Fusion,
optional multi-query rewriting and LLM reranking."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .bm25 import BM25
from .chunking import Chunk
from .guard import looks_injected
from .vectors import VectorIndex

STRATEGIES = ("bm25", "dense", "hybrid", "hybrid_plus")


@dataclass
class Passage:
    id: str
    chunk: Chunk
    score: float
    found_by: list = field(default_factory=list)
    flagged: bool = False

    def as_dict(self) -> dict:
        return {"id": self.id, "doc": self.chunk.doc, "section": self.chunk.header, "page": self.chunk.page,
                "text": self.chunk.text, "score": round(self.score, 4), "found_by": self.found_by,
                "flagged": self.flagged}


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: score = sum over lists of 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for r, i in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + r)
    return fused


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder):
        self.chunks = chunks
        texts = [c.indexed_text for c in chunks]
        self.bm25 = BM25(texts)
        self.dense = VectorIndex(embedder, texts)
        self.flags = [looks_injected(c.text) for c in chunks]

    def _ranked(self, kind: str, query: str, depth: int) -> list[int]:
        s = np.asarray(self.bm25.scores(query) if kind == "bm25" else self.dense.scores(query))
        order = np.argsort(-s)[:depth]
        return [int(i) for i in order if kind != "bm25" or s[i] > 0]

    def search(self, queries: list[str], strategy: str = "hybrid", k: int = 6, depth: int = 30) -> list[Passage]:
        kinds = {"bm25": ["bm25"], "dense": ["dense"]}.get(strategy, ["bm25", "dense"])
        lists, who = [], {}
        for q in queries:
            for kind in kinds:
                ranked = self._ranked(kind, q, depth)
                lists.append(ranked)
                for i in ranked[:k]:
                    who.setdefault(i, set()).add(kind)
        fused = rrf(lists)
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Passage(f"S{n}", self.chunks[i], fused[i], sorted(who.get(i, [])), self.flags[i])
                for n, i in enumerate(top, 1)]

    def best_raw(self, query: str) -> tuple[float, float]:
        """Best BM25 score and best cosine for a query (used to skip hopeless questions)."""
        return float(max(self.bm25.scores(query), default=0.0)), float(np.max(self.dense.scores(query)))
