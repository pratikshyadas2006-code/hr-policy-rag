"""Central configuration. Every value can be overridden with an environment variable (see .env.example)."""
import os
from pathlib import Path

try:  # optional: load a local .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data" / "policies"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", ROOT / "results" / "index"))
RESULTS_DIR = ROOT / "results"

# Chunking
CHUNK_MAX_CHARS = int(os.getenv("CHUNK_MAX_CHARS", 700))

# Embeddings: "auto" tries sentence-transformers first and falls back to TF-IDF
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto")  # auto | sbert | tfidf
SBERT_MODEL = os.getenv("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Retrieval
TOP_K = int(os.getenv("TOP_K", 3))
# Abstain when the best similarity score is below this value. The right value depends on the
# embedding backend, so it is stored per backend and should be validated on your own questions.
MIN_SCORE_TFIDF = float(os.getenv("MIN_SCORE_TFIDF", 0.20))
MIN_SCORE_SBERT = float(os.getenv("MIN_SCORE_SBERT", 0.35))

# Generation: none (extractive answer, no LLM) | anthropic | ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Evidence-support check (added in v2): the share of the question's content words that must appear
# in the retrieved passages. 0 disables the check (v1 behaviour: score threshold only).
MIN_COVERAGE = float(os.getenv("MIN_COVERAGE", 0.5))
