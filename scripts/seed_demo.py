"""Create a ready-to-try demo: one tenant, the fictional Acme documents, and users with different permissions.

  python scripts/seed_demo.py            # uses RAG_DATA or ./data/demo
Writes the API keys to <data>/DEMO_KEYS.txt (local only, git-ignored).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("RAG_DATA", str(ROOT / "data" / "demo"))
sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.models import UserCtx  # noqa: E402
from app.service import Services  # noqa: E402

spec = json.loads((ROOT / "eval" / "demo_qa.json").read_text(encoding="utf-8"))
services = Services()
tenant = services.store.create_tenant("acme")
admin = UserCtx(0, tenant, (), True, "seed")
for path in sorted((ROOT / "eval" / "demo_corpus").glob("*.md")):
    services.ingest_file(admin, path.name, path.read_bytes(), spec["access"].get(path.name, []))
    print("ingested", path.name, "->", spec["access"].get(path.name) or "everyone")
lines = []
for name, u in spec["users"].items():
    _, key = services.store.create_user(tenant, name, u["groups"], u["admin"])
    role = "admin (sees everything)" if u["admin"] else (", ".join(u["groups"]) or "no groups (public docs only)")
    lines.append(f"{name:6} {role:32} {key}")
(config.DATA / "DEMO_KEYS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\nkeys written to", config.DATA / "DEMO_KEYS.txt")
