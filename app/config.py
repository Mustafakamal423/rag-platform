import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("RAG_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("RAG_MODELS", ROOT / "models"))

EMBED_MODEL = os.environ.get("RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = 384
RERANK_MODEL = os.environ.get("RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

# Optional generator. Without a key the platform falls back to extractive answers.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("RAG_LLM_MODEL", "gemini-3.5-flash-lite")
PRICE_IN_PER_M = float(os.environ.get("RAG_PRICE_IN_PER_M", "0"))     # USD per million input tokens
PRICE_OUT_PER_M = float(os.environ.get("RAG_PRICE_OUT_PER_M", "0"))

QDRANT_URL = os.environ.get("QDRANT_URL", "")   # empty = embedded local mode
# Optional web search (tavily.com). Off for each question unless the user switches it on.
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
# For hosted deployments without a shell: this key signs in as the admin of this company.
ADMIN_KEY = os.environ.get("RAG_ADMIN_KEY", "")
TENANT = os.environ.get("RAG_TENANT", "company")

CHUNK_WORDS = 180
CHUNK_OVERLAP_WORDS = 30
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".txt", ".md"}

# Retrieval
CANDIDATES = 50          # per retriever before fusion
RERANK_TOP = 30          # fused candidates sent to the cross-encoder
FINAL_TOP = 6            # chunks given to the generator
ABSTAIN_BELOW = float(os.environ.get("RAG_ABSTAIN_BELOW", "-0.24"))  # cross-encoder logit; tuned on half of eval/demo_qa.json, see README
GROUNDED_THRESHOLD = 0.62   # cosine between an answer sentence and its closest source chunk
