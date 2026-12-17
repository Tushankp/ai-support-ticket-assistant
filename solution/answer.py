"""Turn the chosen sources into a public answer and, when needed, a separate developer fix."""
import re

from .privacy import IDENTIFIER_RE

MODULE_NAMES = {"finance": "finance", "inventory": "inventory", "sales": "sales", "procurement": "purchasing",
                "hr_payroll": "HR and payroll", "other": "system"}


SENSITIVE_ANSWER = {
    "summary": "Thank you for telling us. This is not something an automated assistant should answer, "
               "so it needs a person's urgent attention.",
    "steps": ["If anyone is in immediate danger, call your local emergency number now.",
              "If it is about your workplace, you can also contact HR or someone you trust directly. "
              "You do not need to share details in this ticket."],
    "audience": "client",
}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def public_steps(doc: dict) -> list[str]:
    if doc["type"] == "module_note":
        return [doc["solution"][:1].upper() + doc["solution"][1:]]
    sentences = _sentences(doc["solution"])
    return sentences[1:] or sentences      # the first sentence only repeats the cause


def public_solution(sources: list[dict], *, solvable: bool, clear: bool, technical: bool, missing: list[str],
                    module: str, written: tuple[str, list[str]] | None = None) -> dict:
    """`written` is the text drafted by the LLM from the public sources; without it the sources are quoted."""
    if not solvable:
        return {"summary": "This request needs a person. It has been passed to the support team to arrange the next step.",
                "steps": [], "audience": "client"}
    steps = [] if clear else [f"Please send us: {'; '.join(missing)}."]
    prefix = "" if clear else "If your details confirm the same cause: "
    # Only sources that were NOT fixed by a developer may supply public text.
    safe = [s["doc"] for s in sources if not s["doc"]["developer"]]
    if written and written[1] and safe:
        steps += [prefix + s for s in written[1]]
    else:
        for doc in safe:
            steps += [prefix + s for s in public_steps(doc)]
    audience = "support" if safe and clear else "client"
    if technical:
        summary = f"This {MODULE_NAMES[module]} issue needs our technical team and has been escalated to them."
    elif not sources:
        summary = ("We have no documented answer for this problem, so we will not guess. "
                   "A support specialist needs to investigate it.")
        steps.append("Keep the document numbers, dates and screenshots ready, and do not make correcting entries.")
    elif not clear:
        summary = "We need more information before we can confirm the cause. A similar known problem exists."
    elif written and written[0] and safe:
        summary = written[0]
    elif safe[0]["type"] == "ticket":
        summary = f"This matches a known problem. Likely cause: {safe[0]['root_cause']}"
    else:
        summary = "Our support notes describe this situation."
    return {"summary": summary, "steps": steps, "audience": audience}


def technical_solution(sources: list[dict], technical: bool) -> dict | None:
    if not technical:
        return None
    docs = [s["doc"] for s in sources if s["doc"]["developer"]]
    if not docs:
        return {"root_cause_hypothesis": "Unknown. The ticket shows signs of a technical fault, "
                                         "but no past developer fix matches it.",
                "fix_steps": ["Collect the server logs for the reported time and investigate."],
                "affected_components": []}
    fix = []
    for d in docs:
        fix += [s.replace("Assigned developer only: ", "") for s in _sentences(d["solution"])[1:]] or d["steps"]
    found = {i for d in docs for i in IDENTIFIER_RE.findall(d["solution"])}
    return {"root_cause_hypothesis": " ".join(d["root_cause"] for d in docs),
            "fix_steps": [s[:1].upper() + s[1:] for s in fix],
            "affected_components": sorted(i for i in found if not i.startswith("HF-"))}
