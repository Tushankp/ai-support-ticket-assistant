# AI Support Ticket Assistant

Reads an ERP support ticket, finds similar solved problems, proposes a safe answer, and keeps developer fixes
private. The original task description is in [docs/ASSIGNMENT.md](docs/ASSIGNMENT.md).

**Current version: V1, keyword search and rules, no LLM.**

## Setup

Python 3.10 or newer. V1 needs no packages and no API key.

```bash
git clone <this repository>
cd <repository folder>
cp .env.example .env      # optional: set CANDIDATE_NAME
```

## Commands

```bash
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

To type in a ticket and see the result live, run `python -m solution raise`.

Add `--details` to `evaluate` to see what was wrong for each ticket. Run the tests with `python -m unittest`.

## Code map

| File | Job |
|---|---|
| `solution/kb.py` | Builds the index: one document per past ticket, one per module note bullet |
| `solution/retrieval.py` | BM25 search with scores scaled to 0..1, for the whole ticket and for each clause |
| `solution/decide.py` | Scope, clarity, sources, module and developer decisions |
| `solution/answer.py` | Builds the public answer and the separate developer fix |
| `solution/privacy.py` | Leak check and role-based view |
| `solution/demo.py` | The interactive `raise` command |
| `solution/pipeline.py` | Runs the steps for one ticket; a failed ticket goes to a person |
| `tests/data/` | 32 extra test tickets, never added to the knowledge base |
