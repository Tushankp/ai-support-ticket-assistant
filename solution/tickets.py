"""Create tickets from the terminal, the web page or MCP, and keep them with their results in runs/."""
import json
from datetime import datetime, timezone

from . import config

RUNS = config.ROOT / "runs"
TICKETS, PREDICTIONS = RUNS / "raised_tickets.jsonl", RUNS / "raised_predictions.jsonl"
MODULE_HELP = {
    "finance": "supplier bills, payments, bank, cash book, month end",
    "inventory": "stock, stores, batches, serial numbers, labels",
    "sales": "customer orders, deliveries, invoices, returns",
    "procurement": "purchase orders, suppliers, goods received",
    "hr_payroll": "employees, leave, attendance, salary, payslips",
}


def make(subject: str, description: str, client_id: str | None = None, module: str | None = None) -> dict:
    used = len(TICKETS.read_text(encoding="utf-8").splitlines()) if TICKETS.exists() else 0
    return {"ticket_id": f"T-{80001 + used}", "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "client_id": client_id or "C-000", "priority": "P3", "module": module or None, "subject": subject,
            "description": description, "attachments_text": None}


def save(ticket: dict, prediction: dict) -> None:
    RUNS.mkdir(exist_ok=True)
    for path, record in ((TICKETS, ticket), (PREDICTIONS, prediction)):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
