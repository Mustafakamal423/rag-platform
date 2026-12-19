# Architecture

Two paths share one store: **ingestion** (writing documents) and **query** (answering). Permissions are decided
by who is asking (`UserCtx`: tenant, groups, admin flag) and are enforced inside every read.

## Query path

```mermaid
flowchart TD
    U[Browser UI / API client<br/>x-api-key] --> A[FastAPI<br/>key to UserCtx, 30 chats/min rate limit]
    A --> C{Answer cache hit?<br/>key = tenant + groups + admin + query + corpus version}
    C -- yes --> R
    C -- no --> I{Overview question?<br/>summarize / what is this about / what documents}
    I -- yes --> O[Opening chunks of the documents<br/>this user may see] --> G
    I -- no --> S

    subgraph S[Hybrid retrieval, same filter on both]
        direction LR
        B[BM25<br/>SQLite FTS5] --> F[Reciprocal Rank Fusion, k=60]
        V[Vector search<br/>Qdrant + bge-small] --> F
    end

    S --> H[Hydrate chunks<br/>permission re-checked in SQL] --> RR[Cross-encoder rerank<br/>top 30]
    RR --> W{Top score below<br/>abstain threshold?}
    W -- "weak and LLM available" --> U2[LLM rewrites the question<br/>into up to 3 alternative queries]
    U2 --> S2[Search again through the same<br/>permission-checked retriever] --> W2{Still weak?}
    W2 -- yes --> N[Refuse: could not find this<br/>no LLM call, no hallucination]
    W2 -- no --> G
    W -- no --> G[Generator<br/>Gemini, or extractive fallback]
    G --> K[Groundedness check<br/>sentence similarity, every number must appear in sources, citations must exist]
    K --> R[Answer + citations + flags]
    N --> R
    R --> L[(queries table<br/>latency, tokens, cost, flags)]
```

## Ingestion path

```mermaid
flowchart LR
    UP[Upload or URL] --> V1[Validate<br/>size, extension, SSRF guard<br/>re-checked on every redirect]
    V1 --> P[Parse<br/>pdf, docx, xlsx, txt, md]
    P --> CH[Structure-aware chunks<br/>up to 180 words, 30 overlap<br/>short paragraphs merged,<br/>never across a section or page]
    CH --> E[Embed<br/>title and section prepended]
    E --> SQL[(SQLite<br/>documents, chunks,<br/>doc_groups, FTS5)]
    E --> Q[(Qdrant<br/>vector + payload:<br/>tenant, public, groups)]
    SQL --> VER[Bump corpus version<br/>invalidates cached answers]
```

## Where permissions are enforced

| Layer | Mechanism |
|---|---|
| Identity | API key stored as SHA-256 hash; resolves to `UserCtx` (tenant, groups, admin) |
| BM25 | SQL predicate on tenant and (public OR group match) inside the FTS query |
| Vector | Qdrant payload filter on tenant, public and groups inside the vector query |
| Load | `hydrate()` re-checks visibility against the database before any text leaves the store |
| Overview | `opening_chunks()` and `list_documents()` use the same SQL predicate |
| Cache | key includes tenant, groups and admin flag, so one user's answer is never served to another |
| Memory | conversation history is read only for the owning user |
| Query rewriting | model-suggested queries go through the same retriever, so they cannot widen access |

## Modules

| File | Responsibility |
|---|---|
| `app/main.py` | HTTP API, auth dependency, rate limit, analytics, benchmark results endpoint |
| `app/service.py` | wires store, embedder, reranker, engine; file and URL ingest |
| `app/ingest.py` | parsing, chunking, SSRF guard |
| `app/index.py` | SQLite + Qdrant store, access-control predicates, hydration |
| `app/retrieval.py` | the four retrieval modes, RRF, reranking, stage timings |
| `app/rag.py` | question understanding, answer generation, abstention, groundedness check, cache, memory |
| `app/llm.py` | Gemini REST client with retries and token accounting |
| `app/embed.py` | embedder and reranker wrappers (plus deterministic test doubles) |
| `app/static/index.html` | dashboard UI (no build step) |
| `eval/` | reproducible evaluations (see README) |
