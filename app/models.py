from dataclasses import dataclass, field


@dataclass(frozen=True)
class UserCtx:
    """Who is asking. Every retrieval call takes one; there is no unauthenticated path to the index."""
    user_id: int
    tenant_id: int
    groups: tuple = ()
    is_admin: bool = False
    name: str = ""


@dataclass
class Block:
    """A piece of a parsed document before chunking."""
    text: str
    page: int | None = None
    section: str = ""


@dataclass
class Chunk:
    text: str
    page: int | None = None
    section: str = ""
    ord: int = 0

    def indexed_text(self, title: str) -> str:
        """Contextual header: the title and section travel with the chunk into both indexes."""
        head = " > ".join(p for p in (title, self.section) if p)
        return f"{head}\n{self.text}" if head else self.text


@dataclass
class Hit:
    chunk_id: int
    doc_id: int
    title: str
    source: str
    page: int | None
    section: str
    text: str
    score: float = 0.0
    ranks: dict = field(default_factory=dict)
