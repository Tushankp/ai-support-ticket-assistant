"""Paths, tunable numbers and environment settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
DEFAULT_MODULES = ROOT / "data" / "modules"
INDEX_PATH = ROOT / "index" / "kb.json"
RESULTS = ROOT / "results"          # output of the compare command, shown in the web page
VECTORS_PATH = ROOT / "index" / "vectors.npz"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")

# Retrieval (scores are 0..1, see retrieval.py)
# min_score: below this the knowledge base has no usable answer
# second_min_score: a second source must be stronger, because it answers only part of the ticket
# code_bonus: added when the ticket and the source share an error code
SEARCH = {
    "bm25": {"min_score": 0.30, "second_min_score": 0.36, "code_bonus": 0.35},
    "hybrid": {"min_score": 0.46, "second_min_score": 0.56, "code_bonus": 0.20},
}
KEYWORD_WEIGHT = 0.3      # the rest is the weight of the embedding similarity
COSINE_RANGE = (0.5, 0.9)   # bge similarities live in this band; it is stretched to 0..1
MAX_CITATIONS = 3

# LLM step
LLM_TIMEOUT = 12.0        # seconds for all attempts; leaves room for rules inside the 15 second target
LLM_BACKUP_AFTER = 4.0    # seconds before a slow main model gets help from the backup model
LLM_CANDIDATES = 10       # sources shown to the model
MAX_TICKET_CHARS = 4000   # per field

# Clarity: fewer informative words than this means the ticket is too vague
MIN_INFORMATIVE_WORDS = 5


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env. Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def search_mode() -> str:
    mode = os.environ.get("SEARCH_MODE", "hybrid").lower()
    return mode if mode in SEARCH else "hybrid"


def candidate_name() -> str:
    return os.environ.get("CANDIDATE_NAME") or "Tushankp"
