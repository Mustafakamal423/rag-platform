| Retrieval mode | nDCG@10 | Recall@10 | MRR@10 | p50 latency | p95 latency |
|---|---|---|---|---|---|
| BM25 only | 0.679 | 0.816 | 0.640 | 10 ms | 17 ms |
| Vector only (bge-small) | 0.720 | 0.845 | 0.685 | 60 ms | 75 ms |
| Hybrid (BM25 + vector, RRF) | 0.735 | 0.863 | 0.700 | 77 ms | 101 ms |
| Hybrid + cross-encoder rerank | 0.678 | 0.830 | 0.639 | 1891 ms | 2514 ms |
