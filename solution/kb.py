"""Build and load the knowledge base index.

Every past ticket is one document. Every module note is split into paragraphs and bullets, because
one bullet answers one problem; all of them are cited under the same MOD-... id.
"""
import json
import re
from pathlib import Path

from . import config
from .text import codes

# How the support team words a hand-over to somebody outside the support process.
HANDOFF_RE = re.compile(r"\b(?:sent|routed|passed)\b[^.]*\bto the (?:project team|account manager|client's it team)"
                        r"|\boutside erp support\b", re.I)
PREFIX_MODULE = {"FIN": "finance", "INV": "inventory", "SAL": "sales", "PRC": "procurement", "HR": "hr_payroll"}


def ticket_doc(t: dict) -> dict:
    solution = re.sub(r"^after asking,\s*", "", t.get("solution") or "", flags=re.I)
    solution = solution[:1].upper() + solution[1:]
    problem = f"{t['subject']}. {t['description']}"
    found = sorted(set(t.get("error_codes") or []) | set(codes(problem)))
    prefixes = [c.split("-")[0] for c in found if c.split("-")[0] in PREFIX_MODULE]
    return {
        "id": t["ticket_id"], "type": "ticket", "problem": problem,
        "root_cause": t.get("root_cause") or "", "solution": solution,
        "steps": t.get("resolution_steps") or [], "codes": found,
        "developer": t.get("resolved_by_role") == "developer",
        "handoff": bool(HANDOFF_RE.search(solution)), "actionable": True,
        "module_hint": PREFIX_MODULE[prefixes[0]] if prefixes else t.get("module"),
    }


def note_docs(path: Path) -> list[dict]:
    module, docs = path.stem, []
    blocks = re.split(r"\n\s*\n|\n(?=- )", path.read_text(encoding="utf-8-sig"))
    for block in (" ".join(b.split()) for b in blocks):
        if len(block.split()) < 6:
            continue
        bullet = re.match(r"- ([^:]+): (.+)", block)
        docs.append({
            "id": f"MOD-{module.upper()}", "type": "module_note",
            "problem": bullet.group(1) if bullet else "",
            "root_cause": "", "solution": bullet.group(2) if bullet else block,
            "steps": [], "codes": codes(block), "developer": False, "handoff": False,
            "actionable": bool(bullet), "module_hint": module,
        })
    return docs


def build(tickets_path: Path) -> list[dict]:
    tickets = json.loads(Path(tickets_path).read_text(encoding="utf-8-sig"))
    beside = Path(tickets_path).resolve().parent.parent / "modules"
    modules_dir = beside if beside.is_dir() else config.DEFAULT_MODULES
    docs = [ticket_doc(t) for t in sorted(tickets, key=lambda t: t["ticket_id"])]
    for path in sorted(modules_dir.glob("*.txt")):
        docs += note_docs(path)
    return docs


def save(docs: list[dict], path: Path = config.INDEX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(docs, indent=1, ensure_ascii=False), encoding="utf-8")


def load(path: Path = config.INDEX_PATH) -> list[dict]:
    if not path.exists():   # allow predict/evaluate on a fresh clone without running index first
        save(build(config.DEFAULT_TICKETS), path)
    return json.loads(path.read_text(encoding="utf-8"))
