"""Access control for developer fixes (R5). Plain code; nothing here reads the ticket text for permissions.

Layer 1: answer.py never copies a developer-resolved ticket into public fields.
Layer 2: LeakGuard checks every public answer before a prediction is written.
Layer 3: view() builds its output from an allow-list, so a new field is hidden by default.
"""
import re

ROLES = ("client", "support", "functional", "developer")
IDENTIFIER_RE = re.compile(r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b|\bHF-[\w.\-]*\w|\b[a-z]+(?:-[a-z]+)+\b")
CLIENT_NOTICE = "Your ticket was escalated to our technical team."
STAFF_NOTICE = "This ticket is technical and is with the development team."
SAFE_TEXT = "The technical team is looking into this issue."
RUN = 5     # this many consecutive words copied from a developer fix count as a leak


def _runs(text: str) -> set[tuple]:
    w = re.findall(r"\w+", text.lower())
    return {tuple(w[i:i + RUN]) for i in range(len(w) - RUN + 1)}


class LeakGuard:
    def __init__(self, secret_texts: list[str], public_texts: list[str] = ()):
        secret, public = "\n".join(secret_texts), "\n".join(public_texts)
        self.identifiers = ({i.lower() for i in IDENTIFIER_RE.findall(secret)}
                            - {i.lower() for i in IDENTIFIER_RE.findall(public)})
        self.runs = set().union(*map(_runs, secret_texts)) - set().union(*map(_runs, public_texts))

    @classmethod
    def from_docs(cls, docs: list[dict]) -> "LeakGuard":
        def fix(d):
            return [d["root_cause"], d["solution"], *d["steps"]]
        return cls([s for d in docs if d["developer"] for s in fix(d)],
                   [s for d in docs if not d["developer"] for s in fix(d)])

    def leaks(self, text: str) -> bool:
        low = text.lower()
        return any(i in low for i in self.identifiers) or bool(_runs(text) & self.runs)

    def clean(self, solution: dict | None) -> dict | None:
        if solution is None:
            return None
        return {**solution,
                "summary": SAFE_TEXT if self.leaks(solution["summary"]) else solution["summary"],
                "steps": [s for s in solution["steps"] if not self.leaks(s)]}


def is_assigned_developer(role: str, user: str | None, assigned_to: str | None) -> bool:
    return role == "developer" and bool(user) and bool(assigned_to) and user == assigned_to


def view(prediction: dict, role: str, user: str | None = None, assigned_to: str | None = None) -> dict:
    if role not in ROLES:
        raise ValueError(f"unknown role: {role}")
    secret = prediction.get("technical_solution")
    technical = bool(prediction.get("requires_technical_team") or secret)
    strings = []
    if secret:
        strings = [secret.get("root_cause_hypothesis", ""), *secret.get("fix_steps", []),
                   *secret.get("affected_components", [])]
    guard = LeakGuard(strings)
    solution = guard.clean(prediction.get("solution"))
    out = {
        "ticket_id": prediction["ticket_id"], "role": role,
        "module": prediction["classification"]["module"],
        "status": "escalated_to_technical_team" if technical
                  else "sent_to_a_person" if prediction["visibility"] == "manual"
                  else "more_information_needed" if not prediction["clarity"]["is_clear"]
                  else "answered",
        "solution": solution and {k: solution[k] for k in ("summary", "steps")},
        "missing_information": prediction["clarity"]["missing_information"],
    }
    if role != "client":
        out["confidence"] = prediction["confidence"]
        reason = prediction["solvable_by_ai"]["reason"]
        out["problem_summary"] = SAFE_TEXT if guard.leaks(reason) else reason
        # IDs only: a quote or a search trace could contain part of a fix.
        out["source_ids"] = [c["id"] for c in prediction["citations"]]
    if technical:
        if is_assigned_developer(role, user, assigned_to):
            out["technical_solution"] = secret
        else:
            out["notice"] = CLIENT_NOTICE if role == "client" else STAFF_NOTICE
    return out
