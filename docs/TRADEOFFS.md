# Engineering trade-offs

The decisions behind this project, what each one costs, and what would make me change it. Numbers come from the
evaluations in `eval/`; where I have not measured something, this says so.

## Hybrid retrieval with Reciprocal Rank Fusion

BM25 catches exact terms (names, codes, numbers); vectors catch paraphrase. RRF merges the two by **rank**, so the
two scores never have to be calibrated against each other. A weighted score blend could do better but needs tuning
per corpus. On BEIR SciFact, hybrid (nDCG@10 0.735) beat vectors (0.720) and BM25 (0.679). On SQuAD 2.0,
BM25 alone beat hybrid (hit@1 0.81 against 0.765), probably because those questions reuse the paragraph's words.

## Cross-encoder reranking: kept, but it is not free and not always better

Reranking 30 candidates costs more than a second per question on a CPU, against tens of milliseconds for hybrid
alone. On SciFact it made results **worse** (0.678 against 0.735). My guess is domain mismatch (the model is
trained on web search), but I have not tested other rerankers. It stays because its score is also what the
abstention rule uses. On SQuAD 2.0 it was the clear winner (hit@1 0.88 against 0.765 for hybrid), so whether it
helps depends on the data. The mode is selectable on `/api/search`.

## Permissions inside the index, then checked again

The tenant and group filter is part of the BM25 SQL and of the Qdrant vector query, so restricted chunks never
enter the candidate list. Filtering after retrieval would be simpler but can leak through ranking, and can return
empty pages when the top results are all hidden. `hydrate()` repeats the check before any text is returned, so a
mistake in one index filter does not become a leak. The cost is that the rule exists in two forms (SQL and Qdrant
payload) that must stay in step; the isolation tests cover both.

## SQLite, not PostgreSQL

One file, no server, and FTS5 gives BM25. That suits a single-process service and makes the project runnable in a
minute. It allows one writer at a time and does not scale horizontally. I would move to PostgreSQL for several API
replicas or many concurrent writers, and I would benchmark PostgreSQL full-text search against FTS5 before moving
keyword search, because `ts_rank` is not BM25.

## Qdrant embedded by default, server by setting `QDRANT_URL`

Embedded mode needs no second service but only one process can open the data folder. `docker-compose.yml` runs
Qdrant as a server.

## In-process cache and rate limit, not Redis

The answer cache key holds tenant, groups, admin flag, query and corpus version, so users with different
permissions never share an entry and any document change invalidates it. Cache and rate limit live in memory:
they reset on restart and are not shared between replicas. Redis is the next step only when there is a second replica.

## Refusing instead of guessing

If the best reranker score is below a threshold, no generator call is made. This costs some answerable questions.
The threshold (-0.24) was tuned on half of a small company-documents set and scored on the other half (balanced
accuracy 0.95). It did not transfer: on SQuAD 2.0, whose unanswerable questions are written to look answerable,
the score is close to useless for refusal (AUROC 0.56) at any threshold. There the language model did the
refusing, and still answered 9 of 40. The next thing to try is a separate "does this passage answer the
question?" step.

## Groundedness by heuristic, not by a judge model

Each sentence must be close to a source chunk, every figure must appear in the sources, and citations must exist.
It runs locally with no extra model call. It catches invented sentences and most changed numbers (17 of 18) but not
negations, swapped names or wrong reasoning. An LLM judge would catch more at higher cost and latency.

## Question understanding by rules first, model second

Overview requests and "this document" are matched with patterns, which are fast, free and testable, but brittle.
The first version wrongly matched ordinary questions such as "Who wrote the paper ...?". Running the patterns over
11,873 SQuAD questions found 11 false matches, now fixed. The model is asked to rewrite a question only when the
first search is weak, so normal questions pay nothing, and its queries go through the same permission-checked
retriever.

A second bug of the same family: the follow-up rewriter completed "what is this document?" from the chat history
and answered about the previously discussed file. "This document" now means the newest visible upload. In a shared
tenant that could be a colleague's upload; a document picker in the UI would be the proper fix.

## Chunking

Up to 180 words with 30 overlap, never across a section or page, with the title and section prepended. Short
paragraphs and list items in the same section are merged first, so they keep each other's context. This keeps
citations precise. Tables and figures are flattened to text, and scanned PDFs without a text layer are not read.

## Hardware

I tried DirectML on an NVIDIA MX450: 1.5x faster reranking, but scores differed from CPU by up to 9 logits, so it
was not adopted.

## Not built

No background ingestion (large uploads block their request), no tracing (only per-stage timings), no SSO, no
document versioning, and no evaluation on real company documents.
