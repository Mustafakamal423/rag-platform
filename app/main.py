"""FastAPI application."""
import json
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config, web
from .index import PERSONAL, StorageError
from .models import UserCtx
from .retrieval import MODES
from .service import Services

STATIC = Path(__file__).parent / "static"
EVAL = Path(__file__).parent.parent / "eval"


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    conversation_id: int | None = None
    document_id: int | None = None
    web: bool = False


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str = "hybrid_rerank"
    k: int = Field(default=6, ge=1, le=30)


class UrlRequest(BaseModel):
    url: str = Field(max_length=2000)
    groups: list[str] = []


class SettingsRequest(BaseModel):
    web_search: bool


class UserRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    groups: list[str] = []
    is_admin: bool = False


class FeedbackRequest(BaseModel):
    query_id: int
    rating: int = Field(ge=-1, le=1)
    comment: str = Field(default="", max_length=1000)


def percentile(values, p):
    if not values:
        return 0.0
    values = sorted(values)
    return round(values[min(len(values) - 1, int(len(values) * p))], 1)


def create_app(services: Services | None = None, chats_per_minute=30) -> FastAPI:
    app = FastAPI(title="Enterprise AI Knowledge Platform", version="1.0")
    app.state.services = services
    recent = defaultdict(deque)

    def svc():
        if app.state.services is None:
            app.state.services = Services()
        return app.state.services

    def current_user(x_api_key: str = Header(default="")) -> UserCtx:
        ctx = svc().store.user_for_key(x_api_key) if x_api_key else None
        if not ctx:
            raise HTTPException(401, "missing or invalid API key")
        return ctx

    def admin_user(ctx: UserCtx = Depends(current_user)) -> UserCtx:
        if not ctx.is_admin:
            raise HTTPException(403, "admin only")
        return ctx

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "llm": bool(config.GEMINI_API_KEY),
                "model": config.GEMINI_MODEL if config.GEMINI_API_KEY else "extractive"}

    @app.get("/api/benchmarks")
    def benchmarks():
        """The published evaluation results (no tenant data), for the dashboard's leaderboard."""
        out = {}
        for key, name in (("beir", "results.json"), ("demo", "demo_results.json")):
            try:
                out[key] = json.loads((EVAL / name).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                out[key] = None
        return out

    # ---------- users and documents ----------

    @app.post("/api/users")
    def create_user(body: UserRequest, ctx: UserCtx = Depends(admin_user)):
        user_id, key = svc().store.create_user(ctx.tenant_id, body.name, body.groups, body.is_admin)
        return {"user_id": user_id, "api_key": key, "note": "store this key now; it is not shown again"}

    @app.get("/api/users")
    def list_users(ctx: UserCtx = Depends(admin_user)):
        return svc().store.list_users(ctx.tenant_id)

    @app.delete("/api/users/{user_id}")
    def remove_user(user_id: int, ctx: UserCtx = Depends(admin_user)):
        if user_id == ctx.user_id:
            raise HTTPException(400, "you cannot remove yourself")
        if not svc().store.remove_user(ctx.tenant_id, user_id):
            raise HTTPException(404, "user not found")
        return {"removed": user_id}

    @app.post("/api/users/{user_id}/key")
    def new_key(user_id: int, ctx: UserCtx = Depends(admin_user)):
        key = svc().store.new_key(ctx.tenant_id, user_id)
        if not key:
            raise HTTPException(404, "user not found")
        return {"user_id": user_id, "api_key": key, "note": "the old key no longer works; store this one now"}

    @app.get("/api/me")
    def me(ctx: UserCtx = Depends(current_user)):
        return {"id": ctx.user_id, "name": ctx.name, "is_admin": ctx.is_admin,
                "groups": [g for g in ctx.groups if not g.startswith(PERSONAL)],
                "web_search": web.available() and svc().store.web_allowed(ctx.tenant_id)}

    @app.get("/api/settings")
    def settings(ctx: UserCtx = Depends(admin_user)):
        return {"web_search": svc().store.web_allowed(ctx.tenant_id), "web_key_set": web.available()}

    @app.put("/api/settings")
    def change_settings(body: SettingsRequest, ctx: UserCtx = Depends(admin_user)):
        svc().store.set_web_allowed(ctx.tenant_id, body.web_search)
        return settings(ctx)

    @app.post("/api/documents")
    def upload(file: UploadFile = File(...), groups: str = Form(""), ctx: UserCtx = Depends(current_user)):
        # a plain def runs in a worker thread, so parsing and embedding do not block other requests
        data = file.file.read(config.MAX_UPLOAD_BYTES + 1)
        try:
            return svc().ingest_file(ctx, file.filename or "upload", data, groups.split(","))
        except PermissionError as error:
            raise HTTPException(403, str(error))
        except ValueError as error:
            raise HTTPException(400, str(error))
        except StorageError as error:
            raise HTTPException(503, str(error))
        except Exception:
            raise HTTPException(422, "could not read this file")

    @app.post("/api/documents/url")
    def upload_url(body: UrlRequest, ctx: UserCtx = Depends(current_user)):
        try:
            return svc().ingest_url(ctx, body.url, body.groups)
        except PermissionError as error:
            raise HTTPException(403, str(error))
        except ValueError as error:
            raise HTTPException(400, str(error))
        except StorageError as error:
            raise HTTPException(503, str(error))
        except Exception:
            raise HTTPException(502, "could not fetch that page")

    @app.get("/api/documents")
    def documents(ctx: UserCtx = Depends(current_user)):
        return svc().store.list_documents(ctx)

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: int, ctx: UserCtx = Depends(admin_user)):
        if not svc().store.delete_document(ctx, doc_id):
            raise HTTPException(404, "document not found")
        return {"deleted": doc_id}

    # ---------- search and chat ----------

    @app.post("/api/search")
    def search(body: SearchRequest, ctx: UserCtx = Depends(current_user)):
        if body.mode not in MODES:
            raise HTTPException(400, f"mode must be one of {MODES}")
        hits, timings = svc().retriever.search(ctx, body.query, k=body.k, mode=body.mode)
        return {"timings": timings, "hits": [
            {"doc_id": h.doc_id, "title": h.title, "page": h.page, "section": h.section,
             "score": round(h.score, 4), "text": h.text} for h in hits]}

    def visible_documents(ctx):
        return {d["id"]: d["title"] for d in svc().store.list_documents(ctx)}

    def own_conversation(ctx, conv_id):
        with svc().store.db.connect() as db:
            row = db.execute("SELECT id, doc_id FROM conversations WHERE id=? AND user_id=?",
                             (conv_id, ctx.user_id)).fetchone()
        if not row:
            raise HTTPException(404, "conversation not found")
        return row

    @app.get("/api/conversations")
    def conversations(document_id: int | None = None, ctx: UserCtx = Depends(current_user)):
        titles = visible_documents(ctx)
        with svc().store.db.connect() as db:
            rows = db.execute(
                "SELECT c.id, c.doc_id, (SELECT content FROM messages WHERE conv_id=c.id ORDER BY id LIMIT 1) title,"
                " (SELECT MAX(created) FROM messages WHERE conv_id=c.id) updated FROM conversations c "
                "WHERE c.user_id=? ORDER BY updated DESC, c.id DESC", (ctx.user_id,)).fetchall()
        return [{"id": r["id"], "title": r["title"], "updated": r["updated"], "document_id": r["doc_id"],
                 "document": titles.get(r["doc_id"], "removed document") if r["doc_id"] else None}
                for r in rows if r["title"] and (document_id is None or r["doc_id"] == document_id)][:100]

    @app.get("/api/conversations/{conv_id}")
    def conversation(conv_id: int, ctx: UserCtx = Depends(current_user)):
        row = own_conversation(ctx, conv_id)
        visible = visible_documents(ctx)
        with svc().store.db.connect() as db:
            messages = db.execute("SELECT role, content, meta FROM messages WHERE conv_id=? ORDER BY id",
                                  (conv_id,)).fetchall()
        out = []
        for m in messages:
            meta = json.loads(m["meta"]) if m["meta"] else {}
            text = m["content"]
            # access can change after an answer was written, so check again before showing it
            if m["role"] == "assistant" and not set(meta.get("sources", [])) <= set(visible):
                text, meta = "This answer used a document you can no longer open.", {}
            out.append({"role": m["role"], "content": text, "meta": meta})
        return {"id": row["id"], "document_id": row["doc_id"], "messages": out}

    @app.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: int, ctx: UserCtx = Depends(current_user)):
        own_conversation(ctx, conv_id)
        with svc().store.db.connect() as db:
            db.execute("DELETE FROM messages WHERE conv_id=?", (conv_id,))
            db.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
        return {"deleted": conv_id}

    @app.post("/api/chat")
    def chat(body: ChatRequest, ctx: UserCtx = Depends(current_user)):
        now = time.time()
        window = recent[ctx.user_id]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= chats_per_minute:
            raise HTTPException(429, "too many questions, slow down")
        window.append(now)

        engine = svc().engine
        doc_id = body.document_id
        if body.conversation_id is not None:   # a conversation keeps the document it was started with
            doc_id = own_conversation(ctx, body.conversation_id)["doc_id"]
        if doc_id is not None and doc_id not in visible_documents(ctx):
            raise HTTPException(404, "document not found")
        if body.web and not (web.available() and svc().store.web_allowed(ctx.tenant_id)):
            raise HTTPException(403, "web search is not available")
        try:
            answer = (engine.answer_web(body.question) if body.web
                      else engine.answer(ctx, body.question, body.conversation_id, doc_id))
            meta = {"citations": answer.citations, "abstained": answer.abstained, "grounded": answer.grounded,
                    "flagged": answer.flagged, "sources": answer.sources, "web": body.web}
            conv_id = engine.remember(ctx, body.conversation_id, body.question, answer.text, doc_id, meta)
        except PermissionError:
            raise HTTPException(404, "conversation not found")
        except web.WebUnavailable as error:
            raise HTTPException(502, str(error))
        with svc().store.db.connect() as db:
            query_id = db.execute(
                "INSERT INTO queries(user_id, tenant_id, question, answer, abstained, flagged, grounded, latency_ms,"
                " stage_ms, tokens_in, tokens_out, cost, cached) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ctx.user_id, ctx.tenant_id, body.question, answer.text, int(answer.abstained), int(answer.flagged),
                 answer.grounded, answer.timings.get("total_ms", 0), str(answer.timings), answer.tokens_in,
                 answer.tokens_out, answer.cost, int(bool(answer.timings.get("cached"))))).lastrowid
        return {"query_id": query_id, "conversation_id": conv_id, "answer": answer.text,
                "citations": answer.citations, "abstained": answer.abstained, "grounded": answer.grounded,
                "flagged": answer.flagged, "unsupported": answer.unsupported, "rewritten_query": answer.rewritten,
                "intent": answer.intent, "also_searched": answer.searched_as,
                "generator": answer.generator, "timings": answer.timings}

    @app.post("/api/feedback")
    def feedback(body: FeedbackRequest, ctx: UserCtx = Depends(current_user)):
        with svc().store.db.connect() as db:
            row = db.execute("SELECT id FROM queries WHERE id=? AND user_id=?", (body.query_id, ctx.user_id)).fetchone()
            if not row:
                raise HTTPException(404, "query not found")
            # one rating per person per answer: a new one replaces the old one
            db.execute("DELETE FROM feedback WHERE query_id=? AND user_id=?", (body.query_id, ctx.user_id))
            db.execute("INSERT INTO feedback(query_id, user_id, rating, comment) VALUES(?,?,?,?)",
                       (body.query_id, ctx.user_id, body.rating, body.comment))
        return {"ok": True}

    @app.get("/api/analytics")
    def analytics(ctx: UserCtx = Depends(admin_user)):
        with svc().store.db.connect() as db:
            rows = db.execute("SELECT * FROM queries WHERE tenant_id=? AND id > 0 ORDER BY id", (ctx.tenant_id,)).fetchall()
            ratings = db.execute(
                "SELECT f.rating, COUNT(*) n FROM feedback f JOIN queries q ON q.id=f.query_id "
                "WHERE q.tenant_id=? AND f.id IN (SELECT MAX(id) FROM feedback GROUP BY query_id, user_id) GROUP BY f.rating", (ctx.tenant_id,)).fetchall()
        total = len(rows)
        fresh = [r["latency_ms"] for r in rows if not r["cached"]]
        return {
            "queries": total,
            "abstained_pct": round(100 * sum(r["abstained"] for r in rows) / total, 1) if total else 0,
            "flagged_pct": round(100 * sum(r["flagged"] for r in rows) / total, 1) if total else 0,
            "cache_hit_pct": round(100 * sum(r["cached"] for r in rows) / total, 1) if total else 0,
            "latency_ms": {"p50": percentile(fresh, 0.5), "p95": percentile(fresh, 0.95)},
            "tokens_in": sum(r["tokens_in"] or 0 for r in rows), "tokens_out": sum(r["tokens_out"] or 0 for r in rows),
            "cost_usd": round(sum(r["cost"] or 0 for r in rows), 4),
            "feedback": {("up" if r["rating"] > 0 else "down" if r["rating"] < 0 else "neutral"): r["n"] for r in ratings},
            "series": [{"latency_ms": r["latency_ms"], "grounded": r["grounded"], "abstained": r["abstained"],
                        "cached": r["cached"]} for r in rows[-60:]],
            "unanswered": [r["question"] for r in rows if r["abstained"]][-10:],
            "flagged_answers": [{"question": r["question"], "grounded": r["grounded"]} for r in rows if r["flagged"]][-10:],
        }

    return app


app = create_app()   # models and storage load lazily on the first request
