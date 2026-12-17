"""The five metrics, as defined in validation/VALIDATION.md."""


def f1(pairs: list[tuple[bool, bool]]) -> float:
    """pairs = (predicted positive, gold positive)"""
    tp = sum(p and g for p, g in pairs)
    fp = sum(p and not g for p, g in pairs)
    fn = sum(g and not p for p, g in pairs)
    return 1.0 if tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def compute(predictions: list[dict], golds: list[dict]) -> dict:
    rows, n = list(zip(predictions, golds)), len(golds)
    sourced = [(p, g) for p, g in rows if g["relevant_source_ids"]]
    hits = sum(bool({c["id"] for c in p["citations"]} & set(g["relevant_source_ids"])) for p, g in sourced)
    values = {
        "solvability_accuracy": sum(p["solvable_by_ai"]["value"] == g["solvable_by_ai"] for p, g in rows) / n,
        "clarity_f1": f1([(not p["clarity"]["is_clear"], not g["is_clear"]) for p, g in rows]),
        "technical_routing_f1": f1([(p["requires_technical_team"], g["requires_technical_team"]) for p, g in rows]),
        "citation_hit_rate": hits / len(sourced) if sourced else 0.0,
        "avg_cost_usd_per_ticket": sum(p["telemetry"]["cost_usd"] for p in predictions) / n,
    }
    return {k: round(v, 4) for k, v in values.items()}


def extra(predictions: list[dict], golds: list[dict]) -> dict:
    """Useful checks that are not part of metrics.json."""
    rows = list(zip(predictions, golds))
    sourced = [(p, g) for p, g in rows if g["relevant_source_ids"]]
    no_answer = [p for p, g in rows if g["solvable_by_ai"] and not g["relevant_source_ids"]]
    first = sum(bool(p["citations"]) and p["citations"][0]["id"] in g["relevant_source_ids"] for p, g in sourced)
    latency = sorted(p["telemetry"]["latency_ms"] for p in predictions)
    return {
        "module_accuracy": round(sum(p["classification"]["module"] == g["module"] for p, g in rows) / len(rows), 4),
        "first_citation_correct": round(first / max(1, len(sourced)), 4),
        "abstained_when_no_answer": f"{sum(not p['citations'] for p in no_answer)}/{len(no_answer)}",
        "llm_failures": sum("failed" in p["telemetry"]["model"] for p in predictions),
        "p95_latency_ms": latency[-(-95 * len(latency) // 100) - 1],
    }
