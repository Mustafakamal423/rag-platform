"""Hybrid retrieval: BM25 + dense vectors, fused with Reciprocal Rank Fusion, then cross-encoder reranking."""
import time

from . import config
from .index import Store
from .models import Hit, UserCtx

MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion. Scores never need to be comparable across retrievers, only ranks."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i)), scores


class Retriever:
    def __init__(self, store: Store, embedder, reranker=None):
        self.store, self.embedder, self.reranker = store, embedder, reranker

    def search(self, ctx: UserCtx, query, k=config.FINAL_TOP, mode="hybrid_rerank",
               candidates=config.CANDIDATES, rerank_top=config.RERANK_TOP, query_vector=None, doc_id=None):
        """Returns (hits, timings_ms). Every hit is one the user is allowed to see. `doc_id` limits the search to one
        document; it narrows the permission filter and never widens it."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        timings, started = {}, time.perf_counter()

        def lap(name, since):
            timings[name] = round((time.perf_counter() - since) * 1000, 2)

        ranked_lists = []
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            ranked_lists.append(self.store.bm25(ctx, query, candidates, doc_id))
            lap("bm25_ms", t)
        if mode in ("vector", "hybrid", "hybrid_rerank"):
            t = time.perf_counter()
            vector = query_vector if query_vector is not None else self.embedder.embed_queries([query])[0]
            lap("embed_ms", t)
            t = time.perf_counter()
            ranked_lists.append(self.store.vector(ctx, vector, candidates, doc_id))
            lap("vector_ms", t)

        t = time.perf_counter()
        order, fused = rrf(ranked_lists) if len(ranked_lists) > 1 else (ranked_lists[0], {})
        pool = order[:rerank_top if mode == "hybrid_rerank" else k]
        hits = self.store.hydrate(ctx, pool)
        for hit in hits:
            hit.score = fused.get(hit.chunk_id, 0.0)
        lap("fuse_ms", t)

        if mode == "hybrid_rerank" and self.reranker and hits:
            t = time.perf_counter()
            scores = self.reranker.score(query, self.store.indexed_texts(hits))
            for hit, score in zip(hits, scores):
                hit.score = score
            hits.sort(key=lambda h: -h.score)
            lap("rerank_ms", t)
        timings["total_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return hits[:k], timings
