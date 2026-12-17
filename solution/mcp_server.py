"""MCP server: lets an AI client such as Claude Desktop use the assistant as tools.

    python -m solution.mcp_server

An MCP client gives us no proof of who is asking, so these tools show only what support staff may see.
Developer fixes are never returned here.
"""
import logging

from mcp.server import MCPServer

from . import config, kb, llm, privacy, tickets
from .pipeline import Assistant

logging.basicConfig(level=logging.WARNING)      # goes to stderr; stdout belongs to the protocol
server = MCPServer("erp-support-assistant",
                   instructions="Search solved ERP support problems and analyse new tickets. Developer fixes are private.")
_assistant = None


def _get() -> Assistant:
    global _assistant
    if _assistant is None:
        config.load_env()
        _assistant = Assistant(kb.load(), llm.from_env())
    return _assistant


@server.tool()
def search_knowledge_base(query: str, limit: int = 5) -> list[dict]:
    """Find past tickets and module notes that match a problem. Returns IDs, match scores and public solutions."""
    out = []
    for hit in _get().retriever.search(query, k=max(1, min(limit, 10))):
        doc = hit["doc"]
        out.append({"id": doc["id"], "score": hit["score"], "problem": doc["problem"],
                    "solution": privacy.STAFF_NOTICE if doc["developer"] else doc["solution"]})
    return out


@server.tool()
def analyse_ticket(subject: str, description: str, module: str | None = None) -> dict:
    """Analyse a support ticket: scope, clarity, module, routing, sources and a safe answer."""
    p = _get().predict(tickets.make(subject, description, module=module))
    return {**privacy.view(p, "support"), "can_ai_handle_it": p["solvable_by_ai"]["value"],
            "suggested_rewrite": p["clarity"]["suggested_rewrite"]}


if __name__ == "__main__":
    server.run()
