"""Raise one ticket from the terminal and show, step by step, what each viewer would see."""
import json
from datetime import datetime, timezone

from . import config, privacy
from .pipeline import Assistant

RUNS = config.ROOT / "runs"
TICKETS, PREDICTIONS = RUNS / "raised_tickets.jsonl", RUNS / "raised_predictions.jsonl"


def _ask(label: str, required: bool = False) -> str:
    while True:
        value = input(f"{label}: ").strip()
        if value or not required:
            return value
        print("  This field is required.")


def _next_id() -> str:
    used = TICKETS.read_text(encoding="utf-8").count("\n") if TICKETS.exists() else 0
    return f"T-{80001 + used}"


def _append(path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _show(title: str, shown: dict) -> None:
    print(f"\n--- {title} ---")
    solution = shown["solution"] or {"summary": "Sent to a person.", "steps": []}
    print(solution["summary"])
    for n, step in enumerate(solution["steps"], 1):
        print(f"  {n}. {step}")
    if "notice" in shown:
        print(f"Notice: {shown['notice']}")
    if shown.get("technical_solution"):
        fix = shown["technical_solution"]
        print(f"Developer fix. Cause: {fix['root_cause_hypothesis']}")
        for n, step in enumerate(fix["fix_steps"], 1):
            print(f"  {n}. {step}")


def run(assistant: Assistant, subject: str | None = None, description: str | None = None,
        client_id: str | None = None, module: str | None = None) -> dict:
    if not (subject and description):
        print("Raise a support ticket\n")
        client_id = client_id or _ask("Client ID (e.g. C-014)")
        module = module or _ask(f"Module, optional ({', '.join(config.MODULES)})")
        subject = subject or _ask("Subject", required=True)
        description = description or _ask("Describe the problem", required=True)
    RUNS.mkdir(exist_ok=True)
    ticket = {"ticket_id": _next_id(), "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "client_id": client_id or "C-000", "priority": "P3", "module": module or None, "subject": subject,
              "description": description, "attachments_text": None}
    p = assistant.predict(ticket)
    _append(TICKETS, ticket)
    _append(PREDICTIONS, p)

    cited = ", ".join(f"{c['id']} ({c['relevance']:.2f})" for c in p["citations"]) or "none"
    print(f"\n===== {p['ticket_id']} =====")
    for label, value in (
        ("Can AI handle it", f"{'yes' if p['solvable_by_ai']['value'] else 'no'} - {p['solvable_by_ai']['reason']}"),
        ("Is it clear", "yes" if p["clarity"]["is_clear"]
         else "no - missing: " + "; ".join(p["clarity"]["missing_information"])),
        ("Module", p["classification"]["module"]),
        ("Developer needed", "yes" if p["requires_technical_team"] else "no"),
        ("Sources", cited), ("Confidence", p["confidence"]),
        ("Time and cost", f"{p['telemetry']['latency_ms']} ms, ${p['telemetry']['cost_usd']}"),
    ):
        print(f"{label:<17}: {value}")
    _show("CLIENT sees", privacy.view(p, "client"))
    if p["requires_technical_team"]:
        _show("SUPPORT sees", privacy.view(p, "support"))
        _show("ASSIGNED DEVELOPER sees", privacy.view(p, "developer", "dev_17", "dev_17"))
    print(f"\nSaved to {PREDICTIONS.relative_to(config.ROOT)}")
    return p
