"""Deterministic decisions: scope (R1), clarity (R2), sources (R3), developer (R4), module (R6)."""
import re
from collections import Counter

from . import config
from .kb import PREFIX_MODULE
from .text import codes, informative_words, ticket_text

REQUEST_PATTERNS = [
    (r"\b(?:build|develop|design|create|add|make|want|need)\b[^.?!]{0,40}\bnew\b[^.?!]{0,30}"
     r"\b(?:report|screen|feature|dashboard|module|app|integration|page|portal)\b", "a new feature request"),
    (r"\b(?:new|custom)\s+(?:\w+\s+){0,3}(?:feature|dashboard|integration)\b", "a new feature request"),
    (r"\b(?:training|workshop|train (?:our|the|new)|teach)\b", "a training request"),
    (r"\b(?:quotation|price quote|quote for)\b|\b(?:cost|price)\b[^.?!]{0,30}\blicen[cs]es?\b"
     r"|\blicen[cs]es?\b[^.?!]{0,40}\b(?:cost|price|renewal)\b", "a commercial question"),
    (r"\b(?:migrate|migration)\b|\bold system\b", "a data migration project"),
    (r"\b(?:vpn|wi-?fi|keyboard|laptop|mouse|router)\b", "a device or network problem outside the ERP"),
]
DECLARED_GAP_RE = re.compile(
    r"\b(?:do not|don't|dont|didn't) (?:have|know|remember)\b|\bno (?:sample|example|screenshot|details?)\b"
    r"|\bnot sure\b|\bhaven't (?:got|checked)\b|\bwithout (?:a |the )?(?:sample|example|screenshot)\b"
    r"|\bstill deciding\b|\bmaybe\b|\bno idea\b", re.I)
TECH_SIGNAL_RE = re.compile(r"stack ?trace|traceback|deadlock|\bexception\b|null ?pointer|internal server error"
                            r"|\bhttp 5\d\d\b|server (?:is )?down|service (?:has |is )?(?:stopped|crashed)", re.I)
DETAILS = {
    "finance": ["bill, payment or statement number", "accounting period or date range"],
    "inventory": ["item code and store", "delivery, transfer or count number"],
    "sales": ["customer and order or bill number", "date of the order"],
    "procurement": ["supplier and purchase order number", "item and quantity affected"],
    "hr_payroll": ["employee reference and month", "approval status of the attendance or pay run"],
    "other": ["page or task being used", "user and company affected"],
}


# Not an ERP matter at all, and urgent: a person must see it, and we must not ask for order numbers.
SENSITIVE_RE = re.compile(r"\brap(?:e|ed|ist)\b|\bsexual|\bharass|\bmolest|\bsuicid|\bself.?harm|\bkill (?:my|him|her)self\b"
                          r"|\bdomestic violence\b|\b(?:physically |sexually )?assault(?:ed)?\b"
                          r"|\bthreaten(?:ed|ing|s)? (?:me|to (?:kill|hurt|hit))\b", re.I)
SPAM_RE = re.compile(r"\blottery\b|\bclaim (?:your|my|the) (?:prize|reward|gift)|\byou(?:'ve| have)? won\b"
                     r"|\bfree (?:iphone|gift card)\b|\b(?:earn|make) money (?:fast|online)\b", re.I)


SENSITIVE_REASON = "This may be about someone's safety or wellbeing, so a person must handle it urgently."


def is_sensitive(text: str) -> bool:
    return bool(SENSITIVE_RE.search(text))


def scope(text: str, hits: list[dict], min_score: float) -> tuple[bool, float, str]:
    if SPAM_RE.search(text):
        return False, 0.85, "This looks like unrelated or promotional text, not a support problem."
    for pattern, label in REQUEST_PATTERNS:
        if re.search(pattern, text, re.I):
            return False, 0.85, f"This looks like {label}, not a standard support problem, so a person must handle it."
    if hits and hits[0]["doc"]["handoff"] and hits[0]["score"] >= min_score:
        return False, 0.7, "Similar past tickets were handed to another team instead of being solved by support."
    return True, 0.8, "It describes a problem or question about using the ERP, which the assistant should attempt."


def declares_gap(text: str) -> bool:
    """The client says that a fact is missing."""
    return bool(DECLARED_GAP_RE.search(text.replace("\u2019", "'")))


def clarity(ticket: dict, module: str) -> dict:
    text = ticket_text(ticket)
    vague = len(informative_words(text)) < config.MIN_INFORMATIVE_WORDS
    is_clear = not (vague or declares_gap(text))
    missing = ["what you were doing and what happened instead"] if vague else []
    missing += DETAILS[module]
    if not codes(text):
        missing.append("exact error message or a screenshot")
    return clarity_result(text, module, is_clear, missing, None)


def clarity_result(text: str, module: str, is_clear: bool, missing: list[str], rewrite: str | None) -> dict:
    if is_clear:
        return {"is_clear": True, "missing_information": [], "suggested_rewrite": None}
    missing = missing or list(DETAILS[module])
    blanks = "; ".join(f"{m}: [please fill in]" for m in missing)
    return {"is_clear": False, "missing_information": missing,
            "suggested_rewrite": rewrite or f"{text.rstrip('.')}. Additional details - {blanks}."}


def choose_sources(hits: list[dict], limits: dict) -> list[dict]:
    """The best source, plus others only when another part of the ticket has its own strong match."""
    usable = [h for h in hits if h["score"] >= limits["min_score"] and not h["doc"]["handoff"] and h["doc"]["actionable"]]
    chosen = usable[:1]
    for h in usable[1:]:
        if len(chosen) == config.MAX_CITATIONS:
            break
        new_part = h["clause"] is not None and all(h["clause"] != c["clause"] for c in chosen)
        if new_part and h["score"] >= limits["second_min_score"]:
            chosen.append(h)
    return chosen


def module_of(ticket: dict, hits: list[dict]) -> str:
    votes = Counter()
    for h in hits[:5]:
        doc = h["doc"]
        if doc["module_hint"] in config.MODULES:
            # Notes and error codes are certain about the module; a past ticket's portal module may be wrong.
            certain = doc["type"] == "module_note" or doc["codes"]
            votes[doc["module_hint"]] += h["score"] * (1.0 if certain else 0.5)
    for code in codes(ticket_text(ticket)):
        if code.split("-")[0] in PREFIX_MODULE:
            votes[PREFIX_MODULE[code.split("-")[0]]] += 1.0
    if ticket.get("module") in config.MODULES:
        votes[ticket["module"]] += 0.25     # weak hint: the client's choice is often wrong
    return votes.most_common(1)[0][0] if votes else "other"


def needs_developer(text: str, sources: list[dict]) -> bool:
    return any(s["doc"]["developer"] for s in sources) or bool(TECH_SIGNAL_RE.search(text))
