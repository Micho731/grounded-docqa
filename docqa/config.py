"""Settings, read from environment variables (or a local .env file)."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader so no extra dependency is needed. Never overrides real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    docs_dir: str = "demo_docs"
    model: str = "gpt-6.2-sol"                  # any Responses-API model id
    embedding_model: str = "text-embedding-3-small"
    embeddings: str = "auto"                    # auto | openai | local
    top_k: int = 6
    chunk_tokens: int = 220
    chunk_overlap: int = 40
    min_score: float = 0.012                    # below this fused score the answer is "not_found"
    rewrite: bool = True
    rerank: bool = True
    has_key: bool = field(default=False)

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv()
        s = cls()
        s.docs_dir = os.getenv("DOCQA_DOCS_DIR", s.docs_dir)
        s.model = os.getenv("OPENAI_MODEL", s.model)
        s.embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", s.embedding_model)
        s.embeddings = os.getenv("DOCQA_EMBEDDINGS", s.embeddings)
        s.top_k = int(os.getenv("DOCQA_TOP_K", s.top_k))
        s.rewrite = os.getenv("DOCQA_REWRITE", "1") != "0"
        s.rerank = os.getenv("DOCQA_RERANK", "1") != "0"
        s.has_key = bool(os.getenv("OPENAI_API_KEY"))
        return s
