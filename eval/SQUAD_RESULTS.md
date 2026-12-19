SQuAD 2.0: 10 articles, 370 paragraphs.

| Retrieval mode | hit@1 | hit@3 | hit@6 | MRR@10 |
|---|---|---|---|---|
| BM25 only | 0.810 | 0.930 | 0.960 | 0.875 |
| Vector only | 0.655 | 0.870 | 0.925 | 0.770 |
| Hybrid (RRF) | 0.765 | 0.915 | 0.960 | 0.848 |
| Hybrid + rerank | 0.880 | 0.960 | 0.975 | 0.923 |
