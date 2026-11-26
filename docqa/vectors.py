"""Dense vector index. OpenAI embeddings when a key is set, otherwise a local
TF-IDF + truncated SVD (LSA) model so everything also runs offline."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .text import tokenize


class LocalEmbedder:
    name = "local-lsa"

    def __init__(self, corpus: list[str], dims: int = 96):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True)
        X = self.vec.fit_transform(corpus)
        k = max(2, min(dims, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(X)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.svd.transform(self.vec.transform(texts))


class OpenAIEmbedder:
    def __init__(self, client, model: str, cache_dir: str = ".cache"):
        self.client, self.model, self.name = client, model, model
        self.cache = Path(cache_dir) / f"emb-{model}.json"
        self.store = json.loads(self.cache.read_text()) if self.cache.exists() else {}

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        missing = [t for t, k in zip(texts, keys) if k not in self.store]
        for i in range(0, len(missing), 96):
            batch = missing[i:i + 96]
            resp = self.client.embeddings.create(input=batch, model=self.model)
            for t, d in zip(batch, resp.data):
                self.store[hashlib.sha1(t.encode()).hexdigest()] = d.embedding
        if missing:
            self.cache.parent.mkdir(exist_ok=True)
            self.cache.write_text(json.dumps(self.store))
        return np.array([self.store[k] for k in keys])


class VectorIndex:
    def __init__(self, embedder, texts: list[str]):
        self.embedder = embedder
        self.M = self._norm(embedder.embed(texts))

    @staticmethod
    def _norm(M: np.ndarray) -> np.ndarray:
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)

    def scores(self, query: str) -> np.ndarray:
        q = self._norm(self.embedder.embed([query]))[0]
        return self.M @ q
