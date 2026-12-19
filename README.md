# Enterprise AI Knowledge Platform (RAG)

[![CI](https://github.com/Mustafakamal423/rag-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafakamal423/rag-platform/actions/workflows/ci.yml)

Upload your company's documents and ask questions about them in plain language. Every answer shows the passages it
came from, people only get answers from documents they are allowed to see, and when the documents do not contain the
answer it says so instead of guessing.

**Project page:** https://mustafakamal423.github.io/rag-platform/ &nbsp;·&nbsp; **More detail:**
[architecture diagrams](docs/ARCHITECTURE.md) · [engineering trade-offs](docs/TRADEOFFS.md)

![A question about lost laptops and passwords, answered with two quoted source passages](docs/img/cited-answer.jpg)

## Why it exists

A normal chatbot answers from memory, so it can invent facts, and it knows nothing about your own files. This is
**retrieval-augmented generation (RAG)**: the app first finds the relevant passages in your documents, then asks a
language model to answer using only those passages. It adds the two things a company needs before trusting such a tool:
**access control** (the finance team's files never reach the sales team) and **checking** (sources on every answer, and
a refusal when there is no answer).

## How to use it

| Who | What they can do |
|---|---|
| **Admin** | Add documents and choose who sees each one; create employees and send them a sign-in link; delete documents; turn web search on or off; see usage and unanswered questions |
| **Employee** | Open the documents shared with them and ask about one or all of them; add their own files (private, or shared with their own team); reopen past conversations |

1. Sign in as **Admin** or **Employee** with the access key you were given (or open your sign-in link).
2. Add a document (PDF, Word, Excel, text, Markdown or a web page), or open one that is already there.
3. Ask a question, for example "How many days of annual leave do employees get?" or "Summarize this".
4. Read the numbered sources under the answer. **History** keeps your conversations.
5. For something that is not in your documents, tick **Search the web** (off unless you choose it).

![A user without finance access asks for the 2027 budget and is told it is not in their documents](docs/img/access-control.jpg)

## Built with

| Part | Technology |
|---|---|
| Web server and API | Python, FastAPI |
| Vector database | Qdrant (embedded, or its own server with Docker Compose) |
| Keyword search and storage | SQLite (FTS5 / BM25) |
| Embedding model | `bge-small-en-v1.5` (384 numbers per passage, runs on CPU) |
| Re-ranking model | `ms-marco-MiniLM-L-6` cross-encoder |
| Language model | Google Gemini (optional; without it the app quotes the source sentences) |
| Web search | Tavily (optional) |
| Web page | Plain HTML, CSS and JavaScript |
| Delivery | Docker, GitHub Actions (tests, security checks, container smoke test) |

> **Privacy:** with a Gemini key, the passages used for an answer are sent to Google. On Google's free tier they can be
> used to improve its products, so use sample or non-confidential documents there.

Everything under Results was measured on a Windows laptop with no usable GPU. The numbers are real, including the ones
that are not flattering.

## How it works

```
upload (pdf/docx/xlsx/txt/md/url) -> chunks up to 180 words (30 overlap; short paragraphs merged, never across a section)
   -> SQLite FTS5 (BM25)  +  Qdrant (bge-small vectors)       <- tenant + group filter applied in BOTH
   -> Reciprocal Rank Fusion -> cross-encoder rerank -> abstain if weak -> Gemini (or extractive) answer with [n] citations
   -> groundedness check (sentence similarity + every number must appear in the sources + citation validity)
```

- **Hybrid retrieval**: BM25 (SQLite FTS5, porter stemming) + dense vectors (Qdrant), fused with RRF (k=60).
- **Contextual chunk headers**: each chunk is indexed as `title > section: text`.
- **Access control**: tenant isolation and document groups are SQL / Qdrant-payload predicates in the index query,
  then re-checked when results are loaded. Admins see their whole tenant. An employee who uploads
  without choosing a group gets a private file that only they and admins can see. API keys are stored as SHA-256 hashes.
- **Abstention**: if the best reranker score is below a threshold, it says it could not find the answer.
- **Groundedness check**: answer sentences must be close to a source chunk, every figure in the answer must appear
  in the retrieved text, and citations must point to sources that were provided.
- **Question understanding**: overview questions ("what's this document about?", "summarize", "what documents do I
  have?", "what is `handbook` about?") are detected and answered from the opening sections of the documents the user may
  see, with citations. If an ordinary question's first search is weak and a model key is set, the model rewrites it into up
  to three alternative queries using the documents' likely wording; every alternative goes through the same
  permission-checked retriever and the same abstention threshold, so it can rescue a vocabulary mismatch but cannot
  reach restricted documents or force an answer. Normal questions are unaffected (no extra model call).
  "This document" means the newest upload the user can see, whatever was discussed before.
- **Other**: per-user conversation memory with follow-up rewriting, answer cache scoped by tenant + groups,
  SSRF-guarded URL ingest (only public addresses, checked on the address actually connected to), upload limits, rate limiting (30 chats/min),
  feedback, analytics (latency, tokens, abstain rate), a web UI at `/`. Uploading the same file twice keeps one copy.
- **Web search** (optional, `TAVILY_API_KEY`): a per-question switch, off by default, that answers from web results with
  linked sources. Only the typed question is sent to Tavily; documents and chat history are not. Admins can disable it.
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
- On SciFact, hybrid beats either retriever alone (+1.5 nDCG points over vectors, +5.6 over BM25). This does not
  hold on every dataset (see 3).
- **The reranker made SciFact worse.** `ms-marco-MiniLM-L-6` is trained on web search and does not transfer to
  scientific-claim matching (my guess at the cause; I did not test other rerankers). I kept the reranker
  because it helps on question-answering text (see 3) and its score drives the abstention rule, but on a scientific
  corpus you should call the API with `mode: "hybrid"`.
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
| Latency p50 / p95 | 190 ms / 228 ms in the committed run (earlier runs on a busier laptop were up to 640 / 836 ms) |

**Abstention threshold** was tuned on half the questions (even indices) and scored on the other half:
held-out balanced accuracy 0.95. The default of -6.0 I started with scored 0.94 on all questions; the tuned
value (-0.24) scores 0.98. The gap is small.

**Honest caveats**: this corpus is small and written by me, so retrieval is easy (100% hit rate says the test is
easy, not that retrieval is solved). Treat it as a regression test and a demonstration of the security and
abstention behaviour, not a general accuracy claim. A first version of the number test only changed citation
markers and reported 21/21; before the strict number check was added, real number changes were caught 2/18 times,
because embeddings cannot tell "30 days" from "37 days".

### 3. SQuAD 2.0: a larger public test with unanswerable questions

10 Wikipedia articles (370 paragraphs), human-written questions. Reproduce: `python -m eval.squad_eval`
(about 20 minutes on CPU; uses the Gemini key for the end-to-end part).

**Finding the right paragraph** (200 answerable questions):

| Retrieval mode | hit@1 | hit@3 | hit@6 | MRR@10 |
|---|---|---|---|---|
| BM25 only | 0.810 | 0.930 | 0.960 | 0.875 |
| Vector only | 0.655 | 0.870 | 0.925 | 0.770 |
| Hybrid (RRF) | 0.765 | 0.915 | 0.960 | 0.848 |
| **Hybrid + rerank** | **0.880** | **0.960** | **0.975** | **0.923** |

**End to end with `gemini-3.5-flash-lite`** (60 answerable + 40 unanswerable questions):

| Check | Result |
|---|---|
| Answer contains the reference answer | 51/60 (4 wrong, 5 wrongly refused) |
| Cites the reference paragraph | 50/55 answered |
| Passed the groundedness check | 54/55 answered |
| Unanswerable questions refused | 31/40 (9 answered anyway) |

**Findings**
- **The relevance threshold cannot detect near-miss unanswerable questions.** The reranker score barely separates
  them from answerable ones (AUROC 0.56; 0.5 is a coin flip), and re-tuning the threshold does not help
  (held-out balanced accuracy 0.51). The threshold only filters off-topic questions. Refusing near-miss questions
  depends on the language model, so **the extractive fallback should not be trusted to do it**.
- **The groundedness check does not catch them either**: an answer can quote the sources faithfully and still not
  answer the question that was asked.
- **Reranking helps here** (hit@1 0.765 to 0.880), the opposite of SciFact. Test it on your own data.
- **Hybrid did worse than BM25 alone.** SQuAD questions were written while reading the paragraph and reuse its
  words, which favours keyword search.

**Caveats**: 370 paragraphs is a small search space. With 60 and 40 end-to-end questions, treat each rate as
roughly plus or minus 10 to 13 points. "Contains the reference answer" is a string match, so some answers counted
wrong are reasonable (for example `Fe1-xO` where the reference says `FeO`).

### 4. GPU experiment

I tried the DirectML build of ONNX Runtime on the laptop's NVIDIA MX450. Reranking 30 passages took about
1.2 s versus 1.7 s on CPU (1.5x), and scores differed from the CPU by up to 9 logits, so I did not adopt it.
A faster or more accurate reranker needs a real GPU server, not this hardware.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements.lock   # pinned, tested versions
.\.venv\Scripts\python.exe -m app.cli init --tenant acme --admin root      # prints the admin API key once
.\.venv\Scripts\python.exe -m app.cli ingest --tenant acme --dir .\eval\demo_corpus
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000             # UI at http://127.0.0.1:8000
```

To try it with sample data and five users with different permissions:

```powershell
.\.venv\Scripts\python.exe scripts\seed_demo.py      # writes data\demo\DEMO_KEYS.txt (local, git-ignored)
$env:RAG_DATA = "$PWD\data\demo"; .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000, choose Admin (`root`) or Employee, paste that user's key, and ask. Try "What is the total budget for 2027?" as `alice`
(finance, answered with a citation) and as `dave` (no access, refused).

Models download on first use into `models/` (about 65 MB). Note: the embedder is `BAAI/bge-small-en-v1.5`
(384-dim); fastembed serves it as the quantised ONNX build `Qdrant/bge-small-en-v1.5-onnx-Q`, which is what
the numbers above were measured with.

Optional environment variables: `GEMINI_API_KEY`, `TAVILY_API_KEY`, `RAG_LLM_MODEL`, `QDRANT_URL` (use a Qdrant server instead of
embedded mode), `RAG_DATA`, `RAG_MODELS`, `RAG_ABSTAIN_BELOW`.

### Put it online

`render.yaml` deploys the Dockerfile to [Render](https://render.com): choose **New > Blueprint**, pick your copy of
this repository, and enter `RAG_ADMIN_KEY` (at least 24 random characters; you sign in with it as admin) and, if you
want written answers, `GEMINI_API_KEY` (and `TAVILY_API_KEY` for web search). The app uses about 400 MB of memory. A free instance sleeps when idle and has
no permanent disk, so use it for demonstrations, not for documents you need to keep. This blueprint has not been
tried on Render yet.

### Docker

```powershell
docker compose up -d --build                                                 # API on :8000 (set API_PORT to change) + Qdrant server
docker compose exec api python -m app.cli init --tenant acme --admin root    # prints the admin API key once
```

The first upload downloads the models into a volume. CI runs the tests, a dependency audit (`pip-audit`), static
analysis (`bandit`) and a Docker build with a health and authentication check.

### API (header `x-api-key`)

| Endpoint | Purpose |
|---|---|
| `POST /api/documents` (multipart `file`, `groups`) | ingest a file |
| `POST /api/documents/url` | ingest a web page (SSRF-guarded) |
| `GET /api/documents`, `DELETE /api/documents/{id}` | list / delete |
| `POST /api/search` `{query, mode}` | retrieval only; modes `bm25`, `vector`, `hybrid`, `hybrid_rerank` |
| `POST /api/chat` `{question, document_id, conversation_id, web}` | cited answer, groundedness score, abstain flag |
| `GET /api/conversations`, `GET`, `DELETE /api/conversations/{id}` | your own past conversations |
| `GET`, `PUT /api/settings` (admin) | allow or block web search |
| `GET`, `POST /api/users`, `DELETE /api/users/{id}` (admin) | list, create, remove users |
| `POST /api/users/{id}/key` (admin) | replace a user's key |
| `GET /api/me` | who this key belongs to |
| `POST /api/feedback`, `GET /api/analytics` | feedback and usage stats |

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q    # 80 tests, offline (test doubles for embedder and reranker)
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
  there is no rewriting. Overview summaries go through the same groundedness check as other answers, but that
  check has not been evaluated on summaries.
- "Summarize <document you cannot see>" quietly summarizes what you can see instead, so it never confirms a
  restricted document exists.
- Questions that look answerable but are not get through about one time in four with the model, and more
  without it (see Results 3).
- The reranker is a small CPU model (see Results 1 and 4).
- Evaluation uses two public benchmarks and a small self-written corpus; there is no evaluation on real company
  documents.
