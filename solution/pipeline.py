"""One ticket in, one prediction out."""
import logging
import time

from . import answer, decide, embedder
from .privacy import LeakGuard
from .retrieval import Retriever
from .text import ticket_text

log = logging.getLogger(__name__)
MODEL_NAMES = {"bm25": "none (BM25 + rules)", "hybrid": "none (BM25 + embeddings + rules)"}


def confidence(sources: list[dict], hits: list[dict], clear: bool) -> float:
    """Evidence only: how strong the best match is and how far it stands above its nearest rival."""
    if not sources:
        return 0.1
    top = sources[0]["score"]
    rivals = [h["score"] for h in hits if h["doc"] is not sources[0]["doc"]]
    margin = max(0.0, top - max(rivals, default=0.0))
    value = min(0.95, 0.15 + 0.75 * top + 0.5 * margin)
    return round(value if clear else min(0.6 * value, 0.45), 2)


class Assistant:
    def __init__(self, docs: list[dict]):
        self.retriever = Retriever(docs, embedder.doc_vectors(docs))
        self.guard = LeakGuard.from_docs(docs)

    def predict(self, ticket: dict) -> dict:
        start = time.perf_counter()
        try:
            result = self._analyse(ticket)
        except Exception as exc:    # one bad ticket must never stop the batch
            log.warning("ticket %s failed: %r", ticket.get("ticket_id"), exc)
            result = manual_fallback(str(ticket.get("ticket_id") or "UNKNOWN"))
        result["telemetry"] = {"latency_ms": round((time.perf_counter() - start) * 1000, 2), "input_tokens": 0,
                               "output_tokens": 0, "cost_usd": 0.0, "model": MODEL_NAMES[self.retriever.mode]}
        return result

    def _analyse(self, ticket: dict) -> dict:
        if ticket.get("_damaged"):
            raise ValueError("input line is not a valid ticket")
        text = ticket_text(ticket)
        limits = self.retriever.limits
        if decide.is_sensitive(text):
            _, sure, reason = decide.scope(text, [], 0)
            return {**manual_fallback(ticket["ticket_id"]), "solution": dict(answer.SENSITIVE_ANSWER),
                    "solvable_by_ai": {"value": False, "confidence": sure, "reason": reason}}
        hits = self.retriever.search(text)
        solvable, scope_confidence, reason = decide.scope(text, hits, limits["min_score"])
        module = decide.module_of(ticket, hits)
        clear = decide.clarity(ticket, module)
        sources = decide.choose_sources(hits, limits) if solvable else []
        technical = solvable and decide.needs_developer(text, sources)
        public = answer.public_solution(sources, solvable=solvable, clear=clear["is_clear"], technical=technical,
                                        missing=clear["missing_information"], module=module)
        return {
            "ticket_id": ticket["ticket_id"],
            "solvable_by_ai": {"value": solvable, "confidence": scope_confidence, "reason": reason},
            "clarity": clear,
            "classification": {"module": module},
            "requires_technical_team": technical,
            "visibility": "manual" if not solvable else "technical_restricted" if technical else "direct",
            "solution": self.guard.clean(public),
            "technical_solution": answer.technical_solution(sources, technical),
            "citations": _citations(sources),
            "similar_ticket_ids": [h["doc"]["id"] for h in hits
                                   if h["doc"]["type"] == "ticket" and h["score"] >= limits["min_score"]][:3],
            "confidence": confidence(sources, hits, clear["is_clear"]),
        }


def _citations(sources: list[dict]) -> list[dict]:
    out = {}
    for s in sources:
        doc = s["doc"]     # quote the problem side only, never a fix
        out.setdefault(doc["id"], {"source_type": doc["type"], "id": doc["id"], "relevance": s["score"],
                                   "quote": doc["problem"][:500] or None})
    return list(out.values())


def manual_fallback(ticket_id: str) -> dict:
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0,
                           "reason": "The assistant could not process this ticket, so a person must handle it."},
        "clarity": {"is_clear": True, "missing_information": [], "suggested_rewrite": None},
        "classification": {"module": "other"}, "requires_technical_team": False, "visibility": "manual",
        "solution": None, "technical_solution": None, "citations": [], "similar_ticket_ids": [], "confidence": 0.0,
    }
