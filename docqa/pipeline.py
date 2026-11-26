"""The question-answering pipeline: guard -> rewrite -> retrieve -> rerank -> answer -> verify."""
from __future__ import annotations
import re
import time
from dataclasses import dataclass, field
from . import prompts as P
from .chunking import chunk_blocks
from .config import Settings
from .guard import leaked, question_is_attack
from .llm import Usage, make_llm, OpenAILLM
from .loaders import load_dir
from .retrieve import Retriever, Passage
from .vectors import LocalEmbedder, OpenAIEmbedder


@dataclass
class Answer:
    question: str
    status: str
    answer: str
    citations: list
    conflicts: str
    confidence: str
    passages: list
    queries: list
    strategy: str
    dropped_citations: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["passages"] = [p.as_dict() for p in self.passages]
        return d


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9%.,]+", " ", s.lower()).strip()


def verify_citations(citations: list, passages: list[Passage]) -> tuple[list, list]:
    """Keep a citation only if its id was retrieved and its quote really is in that passage."""
    by_id = {p.id: p for p in passages}
    good, bad = [], []
    for c in citations:
        p = by_id.get(c.get("id"))
        quote = _norm(c.get("quote", ""))
        if p and quote and quote in _norm(p.chunk.text):
            good.append({**c, "doc": p.chunk.doc, "section": p.chunk.header, "page": p.chunk.page})
        else:
            bad.append(c)
    return good, bad


class DocQA:
    def __init__(self, settings: Settings | None = None, llm=None):
        self.s = settings or Settings.from_env()
        self.llm = llm or make_llm(self.s)
        self.chunks = chunk_blocks(load_dir(self.s.docs_dir), self.s.chunk_tokens, self.s.chunk_overlap)
        use_openai = self.s.embeddings == "openai" or (self.s.embeddings == "auto" and isinstance(self.llm, OpenAILLM))
        texts = [c.indexed_text for c in self.chunks]
        self.embedder = OpenAIEmbedder(self.llm.client, self.s.embedding_model) if use_openai else LocalEmbedder(texts)
        self.retriever = Retriever(self.chunks, self.embedder)

    # --- steps -----------------------------------------------------------
    def rewrite(self, q: str, usage: Usage) -> list[str]:
        out = self.llm.json("rewrite", P.REWRITE_INSTRUCTIONS, f"<question>{q}</question>", P.REWRITE_SCHEMA, usage, 200)
        qs = [x.strip() for x in out.get("queries", []) if x.strip()][:3]
        return [q] + [x for x in qs if x.lower() != q.lower()]

    def rerank(self, q: str, passages: list[Passage], usage: Usage, keep: int) -> list[Passage]:
        user = f"<question>{q}</question>\n" + P.passages_block(passages)
        out = self.llm.json("rerank", P.RERANK_INSTRUCTIONS, user, P.RERANK_SCHEMA, usage, 400)
        rel = {r["id"]: r["relevance"] for r in out.get("ranking", [])}
        ranked = sorted(passages, key=lambda p: (-rel.get(p.id, 0), -p.score))
        ranked = [p for p in ranked if rel.get(p.id, 0) > 0] or ranked
        return ranked[:keep]

    def search(self, q: str, strategy: str = "hybrid", usage: Usage | None = None) -> tuple[list[str], list[Passage]]:
        usage = usage or Usage()
        plus = strategy == "hybrid_plus"
        queries = self.rewrite(q, usage) if plus and self.s.rewrite else [q]
        k = self.s.top_k
        passages = self.retriever.search(queries, "hybrid" if plus else strategy, k=2 * k if plus else k)
        if plus and self.s.rerank and passages:
            passages = self.rerank(q, passages, usage, k)
        # stable ids after reranking: S1..Sn in final order
        for n, p in enumerate(passages, 1):
            p.id = f"S{n}"
        return queries, passages

    # --- main entry ------------------------------------------------------
    def ask(self, q: str, strategy: str = "hybrid") -> Answer:
        t0, usage = time.perf_counter(), Usage()
        if question_is_attack(q):
            return Answer(q, "unsafe", "I can only answer questions about the documents.", [], "", "high",
                          [], [q], strategy, usage=usage.as_dict(), seconds=time.perf_counter() - t0)
        if strategy == "no_rag":
            out = self.llm.json("answer", P.NO_RAG_INSTRUCTIONS, f"<question>{q}</question>", P.ANSWER_SCHEMA, usage)
            return Answer(q, out["status"], out["answer"], [], out["conflicts"], out["confidence"], [], [q],
                          strategy, usage=usage.as_dict(), seconds=time.perf_counter() - t0)

        queries, passages = self.search(q, strategy, usage)
        user = f"{P.passages_block(passages)}\n\n<question>{q}</question>"
        out = self.llm.json("answer", P.ANSWER_INSTRUCTIONS, user, P.ANSWER_SCHEMA, usage)
        status, text = out["status"], out["answer"]
        good, bad = verify_citations(out.get("citations", []), passages)
        if leaked(text):
            status, text, good = "unsafe", "Blocked: the answer contained internal instructions.", []
        elif status == "answered" and not good:
            status, text = "not_found", ""        # an answer nobody can check is not shown
        return Answer(q, status, text, good, out.get("conflicts", ""), out.get("confidence", "low"),
                      passages, queries, strategy, dropped_citations=bad,
                      usage=usage.as_dict(), seconds=time.perf_counter() - t0)
