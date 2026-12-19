"""SQLite metadata store. Chunk text is also indexed in FTS5 for BM25.

PostgreSQL is the production target; every query here is plain SQL behind this module so it can be ported.
"""
import contextlib
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants(id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, version INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, tenant_id INTEGER NOT NULL REFERENCES tenants(id), name TEXT NOT NULL,
  groups TEXT NOT NULL DEFAULT '', is_admin INTEGER DEFAULT 0, key_hash TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS documents(
  id INTEGER PRIMARY KEY, tenant_id INTEGER NOT NULL REFERENCES tenants(id), title TEXT, source TEXT,
  kind TEXT, public INTEGER NOT NULL DEFAULT 1, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS doc_groups(doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE, grp TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_doc_groups ON doc_groups(grp, doc_id);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY, doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER, page INTEGER, section TEXT, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS conversations(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY, conv_id INTEGER NOT NULL REFERENCES conversations(id), role TEXT, content TEXT,
  created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY, user_id INTEGER, tenant_id INTEGER, question TEXT, answer TEXT, abstained INTEGER,
  flagged INTEGER, grounded REAL, latency_ms REAL, stage_ms TEXT, tokens_in INTEGER, tokens_out INTEGER,
  cost REAL, cached INTEGER DEFAULT 0, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS feedback(
  id INTEGER PRIMARY KEY, query_id INTEGER NOT NULL REFERENCES queries(id), user_id INTEGER, rating INTEGER,
  comment TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
"""


class Database:
    def __init__(self, path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._memory = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self.connect() as db:
            db.executescript(SCHEMA)

    @contextlib.contextmanager
    def connect(self):
        with self._lock:
            db = self._memory or sqlite3.connect(self.path, timeout=30)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            if not self._memory:
                db.execute("PRAGMA journal_mode=WAL")
            try:
                yield db
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                if not self._memory:
                    db.close()
