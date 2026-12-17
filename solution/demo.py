"""Raise one ticket from the terminal and show, step by step, what each viewer would see."""
import json
from datetime import datetime, timezone

from . import config, privacy
from .pipeline import Assistant

RUNS = config.ROOT / "runs"
TICKETS, PREDICTIONS = RUNS / "raised_tickets.jsonl", RUNS / "raised_predictions.jsonl"


MODULE_HELP = {
    "finance": "supplier bills, payments, bank, cash book, month end",
    "inventory": "stock, stores, batches, serial numbers, labels",
    "sales": "customer orders, deliveries, invoices, returns",
    "procurement": "purchase orders, suppliers, goods received",
    "hr_payroll": "employees, leave, attendance, salary, payslips",
}
INTRO = """
RAISE A SUPPORT TICKET
Four short questions. Press Enter to skip an optional one, or Ctrl+C to cancel.

Example of a good ticket
  Subject     : Bill cannot post
  Description : Old month bill is not posting. FIN-AP-217 is shown on the screen.
"""


def _ask(label: str, hint: str, required: bool = False) -> str:
    print(f"\n{label} {'(required)' if required else '(optional)'}\n  {hint}")
    while True:
        value = input("> ").strip()
        if value or not required:
            return value
        print("  Please type something here, this field is required.")


def _ask_module() -> str | None:
    print("\nStep 2 of 4: Which area is it about? (optional)")
    for n, name in enumerate(config.MODULES, 1):
        print(f"  {n}. {name:<12} {MODULE_HELP[name]}")
    print("  Type a number, or press Enter if you are not sure. The assistant will work it out.")
    while True:
        value = input("> ").strip().lower()
        if not value:
            return None
        if value.isdigit() and 1 <= int(value) <= len(config.MODULES):
            return config.MODULES[int(value) - 1]
        if value in config.MODULES:
            return value
        print(f"  Please type a number from 1 to {len(config.MODULES)}, or press Enter to skip.")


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


def _process(assistant: Assistant, ticket: dict) -> dict:
    p = assistant.predict(ticket)
    _append(TICKETS, ticket)
    _append(PREDICTIONS, p)
    cited = ", ".join(f"{c['id']} ({c['relevance']:.2f})" for c in p["citations"]) or "none"
    print(f"\n===== RESULT FOR {p['ticket_id']} =====")
    for label, value in (
        ("Can AI handle it", f"{'yes' if p['solvable_by_ai']['value'] else 'no'} - {p['solvable_by_ai']['reason']}"),
        ("Is it clear", "yes" if p["clarity"]["is_clear"] else "no, more details are needed"),
        ("Module", p["classification"]["module"]),
        ("Developer needed", "yes" if p["requires_technical_team"] else "no"),
        ("Sources", cited), ("Confidence", p["confidence"]),
        ("Time and cost", f"{p['telemetry']['latency_ms']:.0f} ms, ${p['telemetry']['cost_usd']}"),
    ):
        print(f"{label:<17}: {value}")
    _show("CLIENT sees", privacy.view(p, "client"))
    if p["requires_technical_team"]:
        _show("SUPPORT sees", privacy.view(p, "support"))
        _show("ASSIGNED DEVELOPER sees", privacy.view(p, "developer", "dev_17", "dev_17"))
    return p


def run(assistant: Assistant, subject: str | None = None, description: str | None = None,
        client_id: str | None = None, module: str | None = None) -> dict:
    interactive = not (subject and description)
    if interactive:
        print(INTRO)
        client_id = client_id or _ask("Step 1 of 4: Client ID", "Your company's code, for example C-014")
        module = module or _ask_module()
        subject = subject or _ask("Step 3 of 4: Subject", "The problem in a few words, for example: Bill cannot post",
                                  required=True)
        description = description or _ask(
            "Step 4 of 4: Description",
            "What were you doing, what happened, and the error code if you saw one", required=True)
    RUNS.mkdir(exist_ok=True)

    def ticket(text: str) -> dict:
        return {"ticket_id": _next_id(), "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "client_id": client_id or "C-000", "priority": "P3", "module": module or None, "subject": subject,
                "description": text, "attachments_text": None}

    p = _process(assistant, ticket(description))
    if interactive and not p["clarity"]["is_clear"]:
        more = _ask("This ticket needs more details. Add them now?",
                    "Useful: " + "; ".join(p["clarity"]["missing_information"]))
        if more:
            p = _process(assistant, ticket(f"{description.rstrip('.')}. {more}"))
    print(f"\nSaved to {PREDICTIONS.relative_to(config.ROOT)}")
    return p
