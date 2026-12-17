"""One ticket in, one prediction out."""
import logging
import time

from . import analyst, answer, config, decide, embedder, llm
from .privacy import LeakGuard
from .retrieval import Retriever
from .text import ticket_text

log = logging.getLogger(__name__)
RULES = "none (rules)"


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
    def __init__(self, docs: list[dict], model: "llm.LLM | None" = None):
        self.llm = model
        self.retriever = Retriever(docs, embedder.doc_vectors(docs))
        self.guard = LeakGuard.from_docs(docs)

    def predict(self, ticket: dict) -> dict:
        if self.llm:
            self.llm.pace()
        start, reply, name = time.perf_counter(), None, RULES
        try:
            result, reply, name = self._analyse(ticket)
        except Exception as exc:    # one bad ticket must never stop the batch
            log.warning("ticket %s failed: %r", ticket.get("ticket_id"), exc)
            result = manual_fallback(str(ticket.get("ticket_id") or "UNKNOWN"))
        seconds = time.perf_counter() - start
        if reply:   # a cached reply returns at once, so count the time of the real call
            seconds = max(seconds, reply.seconds)
        result["telemetry"] = {
            "latency_ms": round(seconds * 1000, 2), "input_tokens": reply.input_tokens if reply else 0,
            "output_tokens": reply.output_tokens if reply else 0,
            "cost_usd": round(reply.cost_usd, 8) if reply else 0.0, "model": name}
        return result

    def _analyse(self, ticket: dict) -> tuple[dict, "llm.Reply | None", str]:
        if ticket.get("_damaged"):
            raise ValueError("input line is not a valid ticket")
        text = ticket_text(ticket)
        limits, reply, name = self.retriever.limits, None, RULES
        if decide.is_sensitive(text):       # never sent to an outside model
            return _sensitive(ticket), None, RULES
        hits = self.retriever.search(text, k=config.LLM_CANDIDATES)
        judged = None
        if self.llm:
            try:
                judged, reply = analyst.analyse(self.llm, ticket, hits)
                name = reply.model or self.llm.model
            except llm.LLMError as exc:
                log.warning("ticket %s: LLM failed (%s), using rules", ticket["ticket_id"], exc)
                name = f"{RULES} after {self.llm.model} failed"
        if judged and judged.sensitive:
            return _sensitive(ticket), reply, name
        if judged:
            solvable, module, sources = judged.in_scope, judged.module, judged.sources if judged.in_scope else []
            reason = judged.reason or "Judged from the ticket text."
            # The client's own words "I don't have / don't know ..." are a sure sign, whatever the model says.
            is_clear = judged.is_clear and not decide.declares_gap(text)
            clear = decide.clarity_result(text, module, is_clear, judged.missing, judged.rewrite)
        else:
            solvable, _, reason = decide.scope(text, hits, limits["min_score"])
            module = decide.module_of(ticket, hits)
            clear = decide.clarity(ticket, module)
            sources = decide.choose_sources(hits, limits) if solvable else []
        technical = solvable and decide.needs_developer(text, sources)
        public = answer.public_solution(sources, solvable=solvable, clear=clear["is_clear"], technical=technical,
                                        missing=clear["missing_information"], module=module,
                                        written=(judged.summary, judged.steps) if judged else None)
        rules_agree = decide.scope(text, hits, limits["min_score"])[0] == solvable
        if self.guard.leaks(reason):
            reason = "Judged from the ticket text."
        return {
            "ticket_id": ticket["ticket_id"],
            "solvable_by_ai": {"value": solvable, "confidence": 0.9 if judged and rules_agree else 0.7, "reason": reason},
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
            # IDs and scores only, so that a trace can never carry a fix
            "debug": {"search": [{"id": h["doc"]["id"], "score": h["score"], "chosen": h in sources} for h in hits]},
        }, reply, name


def _sensitive(ticket: dict) -> dict:
    return {**manual_fallback(ticket["ticket_id"]), "solution": dict(answer.SENSITIVE_ANSWER),
            "solvable_by_ai": {"value": False, "confidence": 0.95, "reason": decide.SENSITIVE_REASON}}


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
