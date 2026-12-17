"""Paths, tunable numbers and environment settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
DEFAULT_MODULES = ROOT / "data" / "modules"
INDEX_PATH = ROOT / "index" / "kb.json"

MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")

# Retrieval (scores are 0..1, see retrieval.py)
MIN_SCORE = 0.30          # below this the knowledge base has no usable answer
SECOND_MIN_SCORE = 0.36   # a second source must be stronger, because it answers only part of the ticket
CODE_BONUS = 0.35         # added when the ticket and the source share an error code
MAX_CITATIONS = 3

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


def candidate_name() -> str:
    return os.environ.get("CANDIDATE_NAME") or "Tushankp"
