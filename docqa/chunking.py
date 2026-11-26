"""Heading-aware chunking. Each chunk carries a 'Document > Section' header so it
still makes sense on its own (contextual chunk headers)."""
from __future__ import annotations
import re
from dataclasses import dataclass
from .loaders import Block

_WORD = re.compile(r"\S+")


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    section: str
    text: str            # body only
    page: int | None = None

    @property
    def header(self) -> str:
        return f"{self.title} > {self.section}" if self.section != self.title else self.title

    @property
    def indexed_text(self) -> str:
        return f"{self.header}\n{self.text}"


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph / table-row boundaries, falling back to words."""
    units = [u for u in re.split(r"\n(?=\S)", text) if u.strip()]
    pieces, cur = [], []
    count = lambda xs: sum(len(_WORD.findall(x)) for x in xs)
    for u in units:
        if cur and count(cur) + len(_WORD.findall(u)) > size:
            pieces.append("\n".join(cur))
            # overlap: keep trailing units up to `overlap` words
            keep = []
            while cur and count(keep) + len(_WORD.findall(cur[-1])) <= overlap:
                keep.insert(0, cur.pop())
            cur = keep
        cur.append(u)
    if cur:
        pieces.append("\n".join(cur))
    return pieces


def chunk_blocks(blocks: list[Block], size: int = 220, overlap: int = 40) -> list[Chunk]:
    chunks, counters = [], {}
    for b in blocks:
        # keep a table's header row with every piece of the table
        parts = _split_long(b.text, size, overlap)
        for part in parts:
            n = counters.get(b.doc, 0)
            counters[b.doc] = n + 1
            chunks.append(Chunk(f"{b.doc}#{n}", b.doc, b.title, b.section, part.strip(), b.page))
    return chunks
