"""Wiring: builds the store, models and engine, and owns the ingestion workflow."""
import threading

from . import config, ingest
from .embed import Embedder, Reranker
from .index import Store, personal_group
from .rag import RagEngine
from .retrieval import Retriever


class Services:
    def __init__(self, store=None, embedder=None, reranker=None):
        self._ingesting = threading.Lock()
        self.store = store or Store()
        if config.ADMIN_KEY:
            self.store.ensure_admin(config.TENANT, config.ADMIN_KEY)
        self.embedder = embedder or Embedder()
        self.reranker = reranker or Reranker()
        self.retriever = Retriever(self.store, self.embedder, self.reranker)
        self.engine = RagEngine(self.store, self.retriever, self.embedder)

    def check_upload_groups(self, ctx, groups):
        """Admins may assign any group or none (whole tenant). Others only to groups they belong to; with none
        chosen the file is private to them (admins can see it too)."""
        groups = [g.strip() for g in groups if g.strip()]
        if ctx.is_admin:
            return groups
        if not groups:
            return [personal_group(ctx.user_id)]
        if not set(groups) <= set(ctx.groups):
            raise PermissionError("you can only share documents with groups you belong to")
        return groups

    def ingest_blocks(self, ctx, title, source, kind, blocks, groups):
        groups = self.check_upload_groups(ctx, groups)
        chunks = ingest.chunk_blocks(blocks)
        if not chunks:
            raise ValueError("no readable text found in the document")
        with self._ingesting:   # two identical uploads at once must not both pass the duplicate check
            existing = self.store.find_duplicate(ctx.tenant_id, title, groups, chunks)
            if existing:
                self.store.touch_document(ctx.tenant_id, existing)
                return {"doc_id": existing, "title": title, "chunks": len(chunks), "groups": groups,
                        "duplicate": True}
            vectors = self.embedder.embed_documents([c.indexed_text(title) for c in chunks])
            doc_id = self.store.add_document(ctx.tenant_id, title, source, kind, groups, chunks, vectors)
        return {"doc_id": doc_id, "title": title, "chunks": len(chunks), "groups": groups}

    def ingest_file(self, ctx, filename, data, groups):
        if len(data) > config.MAX_UPLOAD_BYTES:
            raise ValueError("file too large")
        blocks, kind = ingest.parse(filename, data)
        title = filename.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        return self.ingest_blocks(ctx, title, filename, kind, blocks, groups)

    def ingest_url(self, ctx, url, groups):
        data = ingest.fetch_url(url)
        blocks, title = ingest.parse_html(data)
        return self.ingest_blocks(ctx, title or url, url, "web", blocks, groups)
