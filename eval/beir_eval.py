"""Retrieval benchmark on BEIR SciFact (5,183 scientific abstracts, 300 test queries with human relevance labels).

Runs the SAME Retriever the API uses, in four modes, and reports nDCG@10, Recall@10, MRR@10 and latency.
  python -m eval.beir_eval            # full run
  python -m eval.beir_eval --queries 50
"""
import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embed import Embedder, Reranker  # noqa: E402
from app.index import Store  # noqa: E402
from app.models import Chunk, UserCtx  # noqa: E402
from app.retrieval import MODES, Retriever  # noqa: E402

BASE = "https://huggingface.co/datasets/BeIR"
FILES = {"corpus.parquet": f"{BASE}/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
         "queries.parquet": f"{BASE}/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
         "qrels.tsv": f"{BASE}/scifact-qrels/resolve/main/test.tsv"}
WORK = Path(__file__).resolve().parent.parent / "data" / "beir"


def download():
    WORK.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        target = WORK / name
        if not target.exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, target)


def load():
    import pyarrow.parquet as pq
    corpus = pq.read_table(WORK / "corpus.parquet").to_pylist()
    queries = {str(r["_id"]): r["text"] for r in pq.read_table(WORK / "queries.parquet").to_pylist()}
    qrels = {}
    for line in (WORK / "qrels.tsv").read_text().splitlines()[1:]:
        qid, did, score = line.split("\t")
        if int(score) > 0:
            qrels.setdefault(qid, set()).add(did)
    return corpus, queries, qrels


def build_index(corpus, embedder):
    store = Store(db_path=WORK / "bench.db", qdrant_path=WORK / "qdrant")
    tenant = store.create_tenant("bench")
    ctx = UserCtx(user_id=1, tenant_id=tenant, groups=(), is_admin=True, name="bench")
    if store.list_documents(ctx):
        print("index already built")
        return store, ctx
    docs = [d for d in corpus if (d.get("text") or "").strip()]
    print(f"embedding {len(docs)} documents ...")
    started = time.time()
    texts = [Chunk(text=d["text"]).indexed_text(d.get("title") or "") for d in docs]
    vectors = embedder.embed_documents(texts, batch_size=64)
    print(f"  embedded in {time.time() - started:.0f}s; writing index ...")
    for doc, vector in zip(docs, vectors):
        store.add_document(tenant, str(doc["_id"]), str(doc["_id"]), "paper", [], [Chunk(text=doc["text"])], [vector])
    return store, ctx


def metrics(ranked, relevant, k=10):
    top = ranked[:k]
    gains = [1.0 if d in relevant else 0.0 for d in top]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    first = next((i for i, g in enumerate(gains) if g), None)
    return {"ndcg": dcg / ideal if ideal else 0.0, "recall": sum(gains) / len(relevant),
            "mrr": 1.0 / (first + 1) if first is not None else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=0, help="limit the number of queries (0 = all)")
    args = parser.parse_args()
    download()
    corpus, queries, qrels = load()
    embedder, reranker = Embedder(), Reranker()
    store, ctx = build_index(corpus, embedder)
    retriever = Retriever(store, embedder, reranker)
    qids = [q for q in qrels if q in queries]
    if args.queries:
        qids = qids[:args.queries]
    print(f"evaluating {len(qids)} queries x {len(MODES)} modes")

    results = {}
    for mode in MODES:
        scores, latencies = [], []
        for n, qid in enumerate(qids, 1):
            hits, timings = retriever.search(ctx, queries[qid], k=10, mode=mode)
            scores.append(metrics([h.title for h in hits], qrels[qid]))
            latencies.append(timings["total_ms"])
            if mode == "hybrid_rerank" and n % 50 == 0:
                print(f"  {mode}: {n}/{len(qids)} queries", flush=True)
        results[mode] = {
            "ndcg@10": round(float(np.mean([s["ndcg"] for s in scores])), 4),
            "recall@10": round(float(np.mean([s["recall"] for s in scores])), 4),
            "mrr@10": round(float(np.mean([s["mrr"] for s in scores])), 4),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 1),
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 1)}
        print(mode, results[mode])

    out = Path(__file__).parent
    (out / "results.json").write_text(json.dumps({"dataset": "BEIR SciFact", "queries": len(qids),
                                                  "documents": len(corpus), "results": results}, indent=2))
    lines = ["| Retrieval mode | nDCG@10 | Recall@10 | MRR@10 | p50 latency | p95 latency |", "|---|---|---|---|---|---|"]
    names = {"bm25": "BM25 only", "vector": "Vector only (bge-small)", "hybrid": "Hybrid (BM25 + vector, RRF)",
             "hybrid_rerank": "Hybrid + cross-encoder rerank"}
    for mode, r in results.items():
        lines.append(f"| {names[mode]} | {r['ndcg@10']:.3f} | {r['recall@10']:.3f} | {r['mrr@10']:.3f} | "
                     f"{r['latency_p50_ms']:.0f} ms | {r['latency_p95_ms']:.0f} ms |")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
