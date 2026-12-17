"""Small text helpers: error codes, tokens and clause splitting."""
import re

CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]{2,6})?-\d{2,4}\b")
STOP = set("""a an and are as at be been but by can cannot cant could did do does doing done dont for from get gets
had has have having he her his how i if in into is isnt it its just me my no not of on one only or our out please pls
same she should so some still than that the their them then there these they this those to too up us was we were what
when where which who why will with won would you your yet also after before again every each""".split())
# Words that say "something is wrong" without saying what.
GENERIC = set("""check help helps issue problem problems error work works working wrong broken urgent need needs today
yesterday since morning fix stuck look looks sort thing things right bad fail fails failed kindly sir team support
asap waiting see sitting system""".split())


def codes(text: str) -> list[str]:
    return sorted(set(CODE_RE.findall(text.upper())))


def stem(word: str) -> str:
    for suffix, keep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and not word.endswith("ss") and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)] + keep
            break
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def words(text: str) -> list[str]:
    text = CODE_RE.sub(" ", text.replace("\u2019", "'")).lower().replace("'", "")
    return [w for w in re.findall(r"[a-z]+|\d+", text) if w not in STOP and len(w) > 1]


def tokens(text: str) -> list[str]:
    return [stem(w) for w in words(text)]


def informative_words(text: str) -> set[str]:
    return {stem(w) for w in words(text) if w not in GENERIC}


def clauses(text: str) -> list[str]:
    """Split a ticket into parts, so that two problems in one ticket are searched separately."""
    parts = re.split(r"(?<=[a-z0-9)])[.?!;](?:\s+|$)|\n+|\b(?:and |we |i )?also\b", text, flags=re.I)
    return [p.strip() for p in parts if len(tokens(p)) >= 3]


def ticket_text(ticket: dict) -> str:
    parts = (str(ticket.get(k) or "").strip(" .") for k in ("subject", "description", "attachments_text"))
    return ". ".join(p for p in parts if p)
