# Enterprise AI Knowledge Platform (RAG)

A multi-tenant question-answering service over company documents. It combines keyword and vector search, enforces
per-document permissions *inside the search queries*, answers with citations, refuses when the documents do not
contain the answer, and checks its own answers against the sources.

Everything below was measured on a Windows laptop with no usable GPU. The numbers are real, including the ones
that are not flattering.

## What it does

```
upload (pdf/docx/xlsx/txt/md/url) -> structure-aware chunks (180 words, 30 overlap, never across a section)
   -> SQLite FTS5 (BM25)  +  Qdrant (bge-small vectors)       <- tenant + group filter applied in BOTH
   -> Reciprocal Rank Fusion -> cross-encoder rerank -> abstain if weak -> Gemini (or extractive) answer with [n] citations
   -> groundedness check (sentence similarity + every number must appear in the sources + citation validity)
```

- **Hybrid retrieval**: BM25 (SQLite FTS5, porter stemming) + dense vectors (Qdrant), fused with RRF (k=60).
- **Contextual chunk headers**: each chunk is indexed as `title > section: text`.
- **Access control**: tenant isolation and document groups are SQL / Qdrant-payload predicates in the index query,
  then re-checked when results are loaded. Admins see their whole tenant. API keys are stored as SHA-256 hashes.
- **Abstention**: if the best reranker score is below a threshold, it says it could not find the answer.
- **Groundedness check**: answer sentences must be close to a source chunk, every figure in the answer must appear
  in the retrieved text, and citations must point to sources that were provided.
- **Question understanding**: overview questions ("what's this document about?", "summarize", "what documents do I
  have?", "what is `handbook` about?") are detected and answered from the opening sections of the documents the user may
  see, with citations. If an ordinary question's first search is weak and a model key is set, the model rewrites it into up
  to three alternative queries using the documents' likely wording; every alternative goes through the same
  permission-checked retriever and the same abstention threshold, so it can rescue a vocabulary mismatch but cannot
  reach restricted documents or force an answer. Normal questions are unaffected (no extra model call).
- **Other**: per-user conversation memory with follow-up rewriting, answer cache scoped by tenant + groups,
  SSRF-guarded URL ingest (re-validated on each redirect), upload limits, rate limiting (30 chats/min),
  feedback, analytics (latency, tokens, abstain rate), a dashboard UI at `/` (chat, documents, live latency and groundedness charts, the retrieval leaderboard, and the evaluation results).
- **LLM**: Gemini over REST when `GEMINI_API_KEY` is set. Without a key it falls back to extractive answers
  (best-matching source sentences, verbatim), so the whole pipeline is testable offline.

## Results

### 1. Retrieval benchmark: BEIR SciFact (5,183 abstracts, 300 labelled queries)

Same `Retriever` code the API uses. Reproduce: `python -m eval.beir_eval` (about 10 minutes on CPU).

| Retrieval mode | nDCG@10 | Recall@10 | MRR@10 | p50 latency |
|---|---|---|---|---|
| BM25 only | 0.679 | 0.816 | 0.640 | 10 ms |
| Vector only (bge-small) | 0.720 | 0.845 | 0.685 | 60 ms |
| **Hybrid (BM25 + vector, RRF)** | **0.735** | **0.863** | **0.700** | 77 ms |
| Hybrid + cross-encoder rerank | 0.678 | 0.830 | 0.639 | about 1.3-1.9 s |

**Findings**
- Hybrid beats either retriever alone (+1.5 nDCG points over vectors, +5.6 over BM25).
- **The reranker made SciFact worse.** `ms-marco-MiniLM-L-6` is trained on web search and does not transfer to
  scientific-claim matching (my guess at the cause; I did not test other rerankers). I kept the reranker
  because it is what makes abstention thresholds usable on company documents (see 2), but on a scientific corpus
  you should call the API with `mode: "hybrid"`.
- Latency is CPU-only and includes rerank scoring of 30 candidates (~1.3 s on this laptop).

### 2. Company-documents evaluation (`python -m eval.demo_eval`)

8 fictional "Acme" documents (3 restricted to finance / HR / sales), 5 users with different groups,
21 answerable questions, 10 unanswerable, 6 questions asking for documents the user must not see.
Extractive answers (no LLM), real embedder and reranker.

| Check | Result |
|---|---|
| Right document retrieved (hit@1 / @3 / @6) | 21/21 at every cutoff |
| Answerable questions answered correctly | 19/21 (0 wrong, 2 wrongly refused) |
| Unanswerable questions correctly refused | 10/10 |
| **Permission leaks** (restricted question, wrong user) | **0/6**, all refused |
| Invented sentence flagged | 21/21 |
| Changed number flagged | 17/18 |
| Faithful answers wrongly flagged | 1/21 |
| Latency p50 / p95 | 640 ms / 836 ms in the committed run (269 / 326 ms in an earlier, quieter run; CPU load matters) |

**Abstention threshold** was tuned on half the questions (even indices) and scored on the other half:
held-out balanced accuracy 0.95. The default of -6.0 I started with scored 0.94 on all questions; the tuned
value (-0.24) scores 0.98. The gap is small.

**Honest caveats**: this corpus is small and written by me, so retrieval is easy (100% hit rate says the test is
easy, not that retrieval is solved). Treat it as a regression test and a demonstration of the security and
abstention behaviour, not a general accuracy claim. A first version of the number test only changed citation
markers and reported 21/21; before the strict number check was added, real number changes were caught 2/18 times,
because embeddings cannot tell "30 days" from "37 days".

### 3. GPU experiment

I tried the DirectML build of ONNX Runtime on the laptop's NVIDIA MX450. Reranking 30 passages took about
1.2 s versus 1.7 s on CPU (1.5x), and scores differed from the CPU by up to 9 logits, so I did not adopt it.
A faster or more accurate reranker needs a real GPU server, not this hardware.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.cli init --tenant acme --admin root      # prints the admin API key once
.\.venv\Scripts\python.exe -m app.cli ingest --tenant acme --dir .\eval\demo_corpus
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000             # UI at http://127.0.0.1:8000
```

To try it with sample data and five users with different permissions:

```powershell
.\.venv\Scripts\python.exe scripts\seed_demo.py      # writes data\demo\DEMO_KEYS.txt (local, git-ignored)
$env:RAG_DATA = "$PWD\data\demo"; .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000, paste a user's key, and ask. Try "What is the total budget for 2027?" as `alice`
(finance, answered with a citation) and as `dave` (no access, refused).

Models download on first use into `models/` (about 65 MB). Note: the embedder is `BAAI/bge-small-en-v1.5`
(384-dim); fastembed serves it as the quantised ONNX build `Qdrant/bge-small-en-v1.5-onnx-Q`, which is what
the numbers above were measured with.

Optional environment variables: `GEMINI_API_KEY`, `RAG_LLM_MODEL`, `QDRANT_URL` (use a Qdrant server instead of
embedded mode), `RAG_DATA`, `RAG_MODELS`, `RAG_ABSTAIN_BELOW`. `docker-compose.yml` starts Qdrant + the API.

### API (header `x-api-key`)

| Endpoint | Purpose |
|---|---|
| `POST /api/documents` (multipart `file`, `groups`) | ingest a file |
| `POST /api/documents/url` | ingest a web page (SSRF-guarded) |
| `GET /api/documents`, `DELETE /api/documents/{id}` | list / delete |
| `POST /api/search` `{query, mode}` | retrieval only; modes `bm25`, `vector`, `hybrid`, `hybrid_rerank` |
| `POST /api/chat` `{question}` | cited answer, groundedness score, abstain flag |
| `POST /api/users` (admin) | create a user with groups |
| `POST /api/feedback`, `GET /api/analytics` | feedback and usage stats |

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q    # 59 tests, offline (test doubles for embedder and reranker)
```

They cover cross-tenant and cross-group isolation, API-key handling, ingest limits and the SSRF guard, RRF,
abstention, grounding (invented sentences, changed numbers, bad citations), caching and per-user memory.

## Limitations (deliberate scope)

- SQLite instead of PostgreSQL, an in-process cache instead of Redis, one process: fine for a demo or a small
  team, not for horizontal scale.
- No Langfuse / OpenTelemetry; observability is structured per-stage timings and the analytics endpoint.
- No agent framework (LangGraph); the pipeline is a fixed sequence on purpose.
- The groundedness check is heuristic. It catches invented sentences and changed figures, but it cannot prove
  every claim true; changed dates written as words, negations and swapped names can slip through.
- Vocabulary gaps still happen: asking about an "engineering budget" when the document says "research and
  development" was refused rather than guessed. Refusing is the safe failure.
- Overview and query rewriting need the model key; offline, overviews fall back to each document's first sentence and
  there is no rewriting. Overview summaries are not verified by the similarity check (they are abstractive).
- "Summarize <document you cannot see>" quietly summarizes what you can see instead, so it never confirms a
  restricted document exists.
- The reranker is a small CPU model (see Results 1 and 3).
- Evaluation uses one public benchmark and a small self-written corpus; there is no evaluation on real company
  documents.
