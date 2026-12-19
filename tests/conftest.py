import io
import sys
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config  # noqa: E402
from app.embed import HashEmbedder, OverlapReranker  # noqa: E402
from app.index import Store  # noqa: E402
from app.service import Services  # noqa: E402


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "TAVILY_API_KEY", "")


@pytest.fixture
def services():
    store = Store(db_path=":memory:", qdrant=QdrantClient(":memory:"))
    return Services(store=store, embedder=HashEmbedder(), reranker=OverlapReranker())


@pytest.fixture
def world(services):
    """Two tenants. Acme has a public handbook, a finance-only budget and an hr-only salary table."""
    s = services.store
    acme, other = s.create_tenant("acme"), s.create_tenant("other")
    users = {}
    for name, tenant, groups, admin in [("root", acme, (), True), ("alice", acme, ("finance",), False),
                                        ("bob", acme, ("sales",), False), ("mallory", other, ("finance",), False)]:
        _, key = s.create_user(tenant, name, groups, admin)
        users[name] = (s.user_for_key(key), key)
    admin = users["root"][0]
    services.ingest_file(admin, "handbook.md", b"# Leave\nEmployees receive 25 days of annual leave. "
                         b"Leave requests go to your manager.", [])
    services.ingest_file(admin, "budget.md", b"# Budget\nThe confidential finance budget for 2027 is 4.2 million "
                         b"dollars. Salary bands are reviewed yearly.", ["finance"])
    services.ingest_file(admin, "salaries.md", b"# Pay\nSalary table: engineers earn 90000. Confidential hr data.",
                         ["hr"])
    other_admin = s.user_for_key(s.create_user(other, "otheradmin", (), True)[1])
    services.ingest_file(other_admin, "handbook.md", b"# Leave\nEmployees receive 25 days of annual leave. "
                         b"The confidential finance budget for 2027 is 9 million dollars.", [])
    return services, users


def minimal_pdf(text):
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for number, body in enumerate(objs, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % number + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (len(objs) + 1, xref))
    return out.getvalue()
