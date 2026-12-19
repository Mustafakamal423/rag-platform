"""Storage and index layer: SQLite (metadata + FTS5/BM25) and Qdrant (vectors).

Permissions are enforced HERE, inside both index queries, not by filtering results afterwards. Results are also
re-checked against the database before they leave this module, so a bug in one index cannot leak a document.
"""
import contextlib
import hashlib
import re
import secrets
import threading

import numpy as np
from qdrant_client import QdrantClient, models

from . import config
from .db import Database
from .models import Chunk, Hit, UserCtx

STOPWORDS = set("""a an and are as at be by for from has have how i in is it its of on or that the this to was
were what when where which who why will with you your do does did can could should would about into than then
there their they them we our not no if so""".split())


PERSONAL = "user:"


def personal_group(user_id):
    return f"{PERSONAL}{user_id}"


def hash_key(key):
    return hashlib.sha256(key.encode()).hexdigest()


def fts_query(text):
    tokens = [t for t in dict.fromkeys(re.findall(r"[a-z0-9]+", text.lower())) if t not in STOPWORDS and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in tokens[:40])


class StorageError(Exception):
    """The vector index could not be written."""


class Store:
    COLLECTION = "chunks"

    def __init__(self, db_path=None, qdrant_path=None, qdrant=None):
        self.db = Database(db_path or config.DATA / "platform.db")
        # Embedded Qdrant is not documented as thread safe and uploads now run beside searches.
        self._vectors = threading.RLock() if qdrant is not None or not config.QDRANT_URL else contextlib.nullcontext()
        if qdrant is not None:
            self.qdrant = qdrant
        elif config.QDRANT_URL:
            self.qdrant = QdrantClient(url=config.QDRANT_URL)
        else:
            self.qdrant = QdrantClient(path=str(qdrant_path or config.DATA / "qdrant"))
        existing = {c.name for c in self.qdrant.get_collections().collections}
        if self.COLLECTION not in existing:
            self.qdrant.create_collection(
                self.COLLECTION,
                vectors_config=models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE))
        with self.db.connect() as db:   # column added later; older databases need it
            if "removed" not in {r["name"] for r in db.execute("PRAGMA table_info(users)")}:
                db.execute("ALTER TABLE users ADD COLUMN removed INTEGER NOT NULL DEFAULT 0")
            if "doc_id" not in {r["name"] for r in db.execute("PRAGMA table_info(conversations)")}:
                db.execute("ALTER TABLE conversations ADD COLUMN doc_id INTEGER")
            if "web_search" not in {r["name"] for r in db.execute("PRAGMA table_info(tenants)")}:
                db.execute("ALTER TABLE tenants ADD COLUMN web_search INTEGER NOT NULL DEFAULT 1")
            if "meta" not in {r["name"] for r in db.execute("PRAGMA table_info(messages)")}:
                db.execute("ALTER TABLE messages ADD COLUMN meta TEXT")

    # ---------- tenants and users ----------

    def create_tenant(self, name):
        with self.db.connect() as db:
            row = db.execute("SELECT id FROM tenants WHERE name=?", (name,)).fetchone()
            if row:
                return row["id"]
            return db.execute("INSERT INTO tenants(name) VALUES(?)", (name,)).lastrowid

    def create_user(self, tenant_id, name, groups=(), is_admin=False):
        """Returns (user_id, api_key). The key is shown once; only its hash is stored."""
        key = "kp_" + secrets.token_urlsafe(32)
        with self.db.connect() as db:
            user_id = db.execute(
                "INSERT INTO users(tenant_id, name, groups, is_admin, key_hash) VALUES(?,?,?,?,?)",
                (tenant_id, name, ",".join(sorted({g for g in groups if not g.startswith(PERSONAL)})), int(is_admin),
                 hash_key(key))).lastrowid
        return user_id, key

    def user_for_key(self, key):
        with self.db.connect() as db:
            row = db.execute("SELECT * FROM users WHERE key_hash=? AND removed=0", (hash_key(key),)).fetchone()
        if not row:
            return None
        groups = tuple(g for g in row["groups"].split(",") if g)
        if not row["is_admin"]:   # a group of one, for files an employee keeps to themselves
            groups += (personal_group(row["id"]),)
        return UserCtx(row["id"], row["tenant_id"], groups, bool(row["is_admin"]), row["name"])

    def ensure_admin(self, tenant_name, key):
        """For hosts with no shell: make sure this exact key belongs to an admin."""
        if len(key) < 24:
            raise ValueError("RAG_ADMIN_KEY must be at least 24 characters of random text")
        tenant_id = self.create_tenant(tenant_name)
        with self.db.connect() as db:
            db.execute("INSERT OR IGNORE INTO users(tenant_id, name, groups, is_admin, key_hash) VALUES(?,?,'',1,?)",
                       (tenant_id, "admin", hash_key(key)))

    def web_allowed(self, tenant_id):
        with self.db.connect() as db:
            row = db.execute("SELECT web_search FROM tenants WHERE id=?", (tenant_id,)).fetchone()
        return bool(row and row["web_search"])

    def set_web_allowed(self, tenant_id, allowed):
        with self.db.connect() as db:
            db.execute("UPDATE tenants SET web_search=? WHERE id=?", (int(allowed), tenant_id))

    def list_users(self, tenant_id):
        with self.db.connect() as db:
            rows = db.execute("SELECT id, name, groups, is_admin FROM users WHERE tenant_id=? AND removed=0 "
                              "ORDER BY id", (tenant_id,)).fetchall()
        return [{"id": r["id"], "name": r["name"], "groups": [g for g in r["groups"].split(",") if g],
                 "is_admin": bool(r["is_admin"])} for r in rows]

    def remove_user(self, tenant_id, user_id):
        """The row is kept and marked, so its id is never handed to a new user who would inherit its history."""
        with self.db.connect() as db:
            return db.execute("UPDATE users SET removed=1, key_hash=? WHERE id=? AND tenant_id=? AND removed=0",
                              ("removed:" + secrets.token_hex(16), user_id, tenant_id)).rowcount > 0

    def new_key(self, tenant_id, user_id):
        """Replace a user's key; the old one stops working immediately."""
        key = "kp_" + secrets.token_urlsafe(32)
        with self.db.connect() as db:
            changed = db.execute("UPDATE users SET key_hash=? WHERE id=? AND tenant_id=? AND removed=0",
                                 (hash_key(key), user_id, tenant_id)).rowcount
        return key if changed else None

    def corpus_version(self, tenant_id):
        with self.db.connect() as db:
            row = db.execute("SELECT version FROM tenants WHERE id=?", (tenant_id,)).fetchone()
        return row["version"] if row else 0

    # ---------- documents ----------

    def find_duplicate(self, tenant_id, title, groups, chunks):
        """Id of a document with the same name, audience and content, or None."""
        groups = sorted({g.strip() for g in groups if g.strip()})
        content = [(c.page, c.section or "", c.text) for c in chunks]
        with self.db.connect() as db:
            for doc in db.execute("SELECT id FROM documents WHERE tenant_id=? AND title=?", (tenant_id, title)).fetchall():
                shared = sorted(r["grp"] for r in db.execute("SELECT grp FROM doc_groups WHERE doc_id=?", (doc["id"],)))
                if shared == groups and content == [(r["page"], r["section"] or "", r["text"]) for r in db.execute(
                        "SELECT page, section, text FROM chunks WHERE doc_id=? ORDER BY ord", (doc["id"],))]:
                    return doc["id"]
        return None

    def touch_document(self, tenant_id, doc_id):
        """Uploading a file again makes it the newest, which is what "this document" refers to."""
        with self.db.connect() as db:
            db.execute("UPDATE documents SET created=CURRENT_TIMESTAMP WHERE id=?", (doc_id,))
            db.execute("UPDATE tenants SET version=version+1 WHERE id=?", (tenant_id,))

    def add_document(self, tenant_id, title, source, kind, groups, chunks, vectors):
        """`groups` empty means visible to the whole tenant; otherwise only to users in one of those groups."""
        groups = sorted({g.strip() for g in groups if g.strip()})
        public = 0 if groups else 1
        with self.db.connect() as db:
            doc_id = db.execute(
                "INSERT INTO documents(tenant_id, title, source, kind, public) VALUES(?,?,?,?,?)",
                (tenant_id, title, source, kind, public)).lastrowid
            db.executemany("INSERT INTO doc_groups(doc_id, grp) VALUES(?,?)", [(doc_id, g) for g in groups])
            ids = []
            for chunk in chunks:
                chunk_id = db.execute(
                    "INSERT INTO chunks(doc_id, ord, page, section, text) VALUES(?,?,?,?,?)",
                    (doc_id, chunk.ord, chunk.page, chunk.section, chunk.text)).lastrowid
                db.execute("INSERT INTO chunks_fts(rowid, text) VALUES(?,?)",
                           (chunk_id, chunk.indexed_text(title)))
                ids.append(chunk_id)
            db.execute("UPDATE tenants SET version=version+1 WHERE id=?", (tenant_id,))
        payload = {"tenant_id": tenant_id, "doc_id": doc_id, "public": bool(public), "groups": groups}
        try:
            for start in range(0, len(ids), 256):
                with self._vectors:
                    self.qdrant.upsert(self.COLLECTION, points=[
                        models.PointStruct(id=i, vector=np.asarray(v, dtype=np.float32).tolist(), payload=payload)
                        for i, v in zip(ids[start:start + 256], vectors[start:start + 256])])
        except Exception as error:   # never leave a listed document that has no vectors
            self._delete_rows(tenant_id, doc_id)
            with contextlib.suppress(Exception):
                self._delete_vectors(doc_id)
            raise StorageError("the search index is unavailable; nothing was saved") from error
        return doc_id

    def delete_document(self, ctx, doc_id):
        if not self._delete_rows(ctx.tenant_id, doc_id):
            return False
        self._delete_vectors(doc_id)
        return True

    def _delete_rows(self, tenant_id, doc_id):
        with self.db.connect() as db:
            row = db.execute("SELECT id FROM documents WHERE id=? AND tenant_id=?", (doc_id, tenant_id)).fetchone()
            if not row:
                return False
            chunk_ids = [r["id"] for r in db.execute("SELECT id FROM chunks WHERE doc_id=?", (doc_id,))]
            db.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in chunk_ids])
            db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            db.execute("UPDATE tenants SET version=version+1 WHERE id=?", (tenant_id,))
        return True

    def _delete_vectors(self, doc_id):
        with self._vectors:
            self.qdrant.delete(self.COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))

    def list_documents(self, ctx):
        sql = ("SELECT d.id, d.title, d.source, d.kind, d.public, d.created, "  # nosec B608
               "(SELECT COUNT(*) FROM chunks WHERE doc_id=d.id) AS chunks, "
               "(SELECT group_concat(grp) FROM doc_groups WHERE doc_id=d.id) AS groups "
               "FROM documents d WHERE d.tenant_id=? AND " + self._visible_sql(ctx)[0] + " ORDER BY d.created DESC, d.id DESC")
        with self.db.connect() as db:
            return [dict(r) for r in db.execute(sql, (ctx.tenant_id, *self._visible_sql(ctx)[1]))]

    # ---------- access control ----------

    # The `nosec B608` marks in this file: only fixed SQL fragments and `?` placeholders are interpolated into
    # query text. Every value that comes from a user or a request is passed as a bound parameter.
    @staticmethod
    def _visible_sql(ctx):
        """SQL predicate on alias `d` (documents): admins see their tenant, others public + their groups."""
        if ctx.is_admin:
            return "1=1", []
        if not ctx.groups:
            return "d.public=1", []
        marks = ",".join("?" * len(ctx.groups))
        return (f"(d.public=1 OR EXISTS(SELECT 1 FROM doc_groups g WHERE g.doc_id=d.id AND g.grp IN ({marks})))",  # nosec B608
                list(ctx.groups))

    @staticmethod
    def _visible_qdrant(ctx):
        must = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=ctx.tenant_id))]
        if not ctx.is_admin:
            should = [models.FieldCondition(key="public", match=models.MatchValue(value=True))]
            if ctx.groups:
                should.append(models.FieldCondition(key="groups", match=models.MatchAny(any=list(ctx.groups))))
            must.append(models.Filter(should=should))
        return models.Filter(must=must)

    # ---------- retrieval ----------

    def bm25(self, ctx, query, limit, doc_id=None):
        match = fts_query(query)
        if not match:
            return []
        predicate, params = self._visible_sql(ctx)
        if doc_id is not None:
            predicate, params = predicate + " AND d.id = ?", [*params, doc_id]
        sql = ("SELECT chunks_fts.rowid AS id FROM chunks_fts "  # nosec B608
               "JOIN chunks c ON c.id = chunks_fts.rowid JOIN documents d ON d.id = c.doc_id "
               f"WHERE chunks_fts MATCH ? AND d.tenant_id = ? AND {predicate} "
               "ORDER BY bm25(chunks_fts) LIMIT ?")
        with self.db.connect() as db:
            return [r["id"] for r in db.execute(sql, (match, ctx.tenant_id, *params, limit))]

    def vector(self, ctx, query_vector, limit, doc_id=None):
        visible = self._visible_qdrant(ctx)
        if doc_id is not None:
            visible.must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
        with self._vectors:
            points = self.qdrant.query_points(
                self.COLLECTION, query=np.asarray(query_vector, dtype=np.float32).tolist(), limit=limit,
                query_filter=visible, with_payload=False).points
        return [p.id for p in points]

    def hydrate(self, ctx, chunk_ids):
        """Load chunks in the given order, re-checking visibility against the database (defence in depth)."""
        if not chunk_ids:
            return []
        predicate, params = self._visible_sql(ctx)
        marks = ",".join("?" * len(chunk_ids))
        sql = ("SELECT c.id, c.doc_id, c.page, c.section, c.text, d.title, d.source FROM chunks c "  # nosec B608
               f"JOIN documents d ON d.id = c.doc_id WHERE c.id IN ({marks}) AND d.tenant_id = ? AND {predicate}")
        with self.db.connect() as db:
            rows = {r["id"]: r for r in db.execute(sql, (*chunk_ids, ctx.tenant_id, *params))}
        return [Hit(chunk_id=i, doc_id=rows[i]["doc_id"], title=rows[i]["title"], source=rows[i]["source"] or "",
                    page=rows[i]["page"], section=rows[i]["section"] or "", text=rows[i]["text"])
                for i in chunk_ids if i in rows]

    def opening_chunks(self, ctx, doc_ids, per_doc=2):
        """The first chunks of each given document, for overview questions. Visibility is enforced in the SQL."""
        if not doc_ids:
            return []
        predicate, params = self._visible_sql(ctx)
        marks = ",".join("?" * len(doc_ids))
        sql = ("SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id "  # nosec B608
               f"WHERE d.id IN ({marks}) AND d.tenant_id = ? AND {predicate} ORDER BY d.id DESC, c.ord ASC")
        with self.db.connect() as db:
            rows = [r["id"] for r in db.execute(sql, (*doc_ids, ctx.tenant_id, *params))]
        hits, seen = self.hydrate(ctx, rows), {}
        out = []
        for hit in hits:
            seen[hit.doc_id] = seen.get(hit.doc_id, 0) + 1
            if seen[hit.doc_id] <= per_doc:
                out.append(hit)
        return out

    def indexed_texts(self, hits):
        return [Chunk(text=h.text, section=h.section).indexed_text(h.title) for h in hits]
