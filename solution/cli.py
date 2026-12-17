"""Command line: index, predict, evaluate, view."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import config, embedder, kb, llm, metrics, privacy
from .pipeline import Assistant


def cmd_index(a) -> int:
    docs = kb.build(Path(a.tickets))
    kb.save(docs)
    vectors = embedder.doc_vectors(docs)
    tickets = sum(d["type"] == "ticket" for d in docs)
    print(f"Indexed {tickets} tickets and {len(docs) - tickets} note passages "
          f"({'keyword search only' if vectors is None else 'keywords + embeddings'})")
    return 0


def _parse_line(line: str, number: int) -> dict:
    try:
        ticket = json.loads(line)
        if isinstance(ticket, dict):
            return ticket
    except json.JSONDecodeError:
        pass
    found = re.search(r"T-\d{4,6}", line)    # keep the id of a damaged line if we can
    return {"ticket_id": found.group() if found else f"LINE-{number}", "_damaged": True}


def cmd_predict(a) -> int:
    assistant = Assistant(kb.load(), llm.from_env())
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(a.input, encoding="utf-8-sig", newline="\n") as src, open(a.output, "w", encoding="utf-8") as out:
        for number, line in enumerate(src, 1):
            if line.strip():
                out.write(json.dumps(assistant.predict(_parse_line(line, number)), ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} predictions to {a.output}")
    return 0


def _wrong(p: dict, g: dict) -> list[str]:
    cited, wanted = {c["id"] for c in p["citations"]}, set(g["relevant_source_ids"])
    checks = {
        "solvable": p["solvable_by_ai"]["value"] == g["solvable_by_ai"],
        "clarity": p["clarity"]["is_clear"] == g["is_clear"],
        "developer": p["requires_technical_team"] == g["requires_technical_team"],
        "module": p["classification"]["module"] == g["module"],
        "sources": bool(cited & wanted) if wanted else not cited,
    }
    return [name for name, ok in checks.items() if not ok]


def _run_all(assistant: Assistant, items: list[dict]) -> tuple[list[dict], list[dict]]:
    """Predict every ticket; returns predictions and a short per-ticket report."""
    predictions = []
    for n, item in enumerate(items, 1):
        predictions.append(assistant.predict(item["input"]))
        print(f"\r  {n}/{len(items)} tickets", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    return predictions, [{"ticket_id": p["ticket_id"], "wrong": _wrong(p, i["gold"]),
                          "cited": [c["id"] for c in p["citations"]], "expected": i["gold"]["relevant_source_ids"]}
                         for p, i in zip(predictions, items)]


def cmd_evaluate(a) -> int:
    from . import demo
    items = json.loads(Path(a.gold).read_text(encoding="utf-8-sig"))
    predictions, rows = _run_all(Assistant(kb.load(), llm.from_env()), items)
    golds = [i["gold"] for i in items]
    result = {"schema_version": "1.0", "candidate_name": config.candidate_name(), "dataset": Path(a.gold).name,
              "n_tickets": len(items), "metrics": metrics.compute(predictions, golds)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    demo.metrics_table(f"{result['dataset']}, {len(items)} tickets",
                       {"Value": {**result["metrics"], **metrics.extra(predictions, golds)}})
    if a.details:
        demo.details_table(rows)
    print(f"Saved to {a.out}")
    return 0


VERSIONS = {    # name: (SEARCH_MODE, uses the LLM)
    "V1 keywords": ("bm25", False),
    "V2 + embeddings": ("hybrid", False),
    "V3 + LLM": ("hybrid", True),
}


def cmd_compare(a) -> int:
    """Run each version of the system on the same tickets, to see what every step adds."""
    from . import demo
    items = json.loads(Path(a.gold).read_text(encoding="utf-8-sig"))
    golds, docs, report = [i["gold"] for i in items], kb.load(), {}
    before = os.environ.get("SEARCH_MODE")
    for name, (search, uses_llm) in VERSIONS.items():
        model = llm.from_env() if uses_llm else None
        if uses_llm and model is None:
            print(f"Skipping {name}: no LLM is configured")
            continue
        print(name, file=sys.stderr)
        os.environ["SEARCH_MODE"] = search
        predictions, rows = _run_all(Assistant(docs, model), items)
        report[name] = {"metrics": {**metrics.compute(predictions, golds), **metrics.extra(predictions, golds)},
                        "tickets": rows}
    os.environ.pop("SEARCH_MODE")
    if before is not None:
        os.environ["SEARCH_MODE"] = before
    out = config.RESULTS / f"{Path(a.gold).stem}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    demo.metrics_table(f"{Path(a.gold).name}, {len(items)} tickets", {n: r["metrics"] for n, r in report.items()})
    print(f"Saved to {out.relative_to(config.ROOT)}")
    return 0


def cmd_view(a) -> int:
    with open(a.predictions, encoding="utf-8-sig") as src:
        for line in src:
            if line.strip() and (p := json.loads(line))["ticket_id"] == a.ticket_id:
                print(json.dumps(privacy.view(p, a.role, a.user, a.assigned_to), indent=2, ensure_ascii=False))
                return 0
    print(json.dumps({"error": f"ticket {a.ticket_id} not found"}))
    return 1


def cmd_raise(a) -> int:
    from . import demo
    try:
        demo.run(Assistant(kb.load(), llm.from_env()), a.subject, a.description, a.client_id, a.module)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled")
        return 1
    return 0


def main(argv=None) -> int:
    config.load_env()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="solution")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index", help="build the search index")
    p.add_argument("--tickets", default=str(config.DEFAULT_TICKETS))
    p.set_defaults(run=cmd_index)
    p = sub.add_parser("predict", help="analyse a JSONL file of tickets")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(run=cmd_predict)
    p = sub.add_parser("evaluate", help="compute the metrics on a file with correct answers")
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--details", action="store_true", help="also print what was wrong for each ticket")
    p.set_defaults(run=cmd_evaluate)
    p = sub.add_parser("view", help="show one ticket as a given viewer sees it")
    p.add_argument("--predictions", required=True)
    p.add_argument("--ticket-id", required=True)
    p.add_argument("--role", required=True, choices=privacy.ROLES)
    p.add_argument("--user")
    p.add_argument("--assigned-to")
    p.set_defaults(run=cmd_view)
    p = sub.add_parser("compare", help="compare keyword search, embeddings and the LLM on the same tickets")
    p.add_argument("--gold", required=True)
    p.set_defaults(run=cmd_compare)
    p = sub.add_parser("raise", help="type in one ticket and see the result in the terminal")
    p.add_argument("--subject")
    p.add_argument("--description")
    p.add_argument("--client-id")
    p.add_argument("--module", choices=config.MODULES)
    p.set_defaults(run=cmd_raise)
    args = ap.parse_args(argv)
    return args.run(args)
