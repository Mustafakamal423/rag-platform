"""Embedding and cross-encoder wrappers. Models run locally on CPU through ONNX (no GPU, no API cost)."""
import hashlib
import re
import threading

import numpy as np

from . import config


def _normalise(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-9)


class Embedder:
    dim = config.EMBED_DIM

    def __init__(self, model_name=config.EMBED_MODEL):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding
                config.MODELS.mkdir(parents=True, exist_ok=True)
                self._model = TextEmbedding(model_name=self.model_name, cache_dir=str(config.MODELS))
            return self._model

    def embed_documents(self, texts, batch_size=32):
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(list(self._load().embed(list(texts), batch_size=batch_size)))

    def embed_queries(self, texts):
        return _normalise(list(self._load().query_embed(list(texts))))


class Reranker:
    def __init__(self, model_name=config.RERANK_MODEL):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
                config.MODELS.mkdir(parents=True, exist_ok=True)
                self._model = TextCrossEncoder(model_name=self.model_name, cache_dir=str(config.MODELS))
            return self._model

    def score(self, query, passages):
        """One relevance logit per passage, in the order given."""
        if not passages:
            return []
        return [float(s) for s in self._load().rerank(query, [p[:2500] for p in passages])]


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests: no downloads, similar text gives similar vectors."""
    dim = config.EMBED_DIM

    def _one(self, text):
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(token.encode(), usedforsecurity=False).hexdigest(), 16) % self.dim] += 1.0
        return vec

    def embed_documents(self, texts, batch_size=32):
        return _normalise([self._one(t) for t in texts]) if texts else np.zeros((0, self.dim), dtype=np.float32)

    embed_queries = embed_documents


class OverlapReranker:
    """Test double: scores by word overlap with the query."""

    def score(self, query, passages):
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        return [len(q & set(re.findall(r"[a-z0-9]+", p.lower()))) - 3.0 for p in passages]
