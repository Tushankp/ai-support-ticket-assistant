# AI Support Ticket Assistant

Reads an ERP support ticket, finds similar solved problems, proposes a safe answer, and keeps developer fixes
private. The original task description is in [docs/ASSIGNMENT.md](docs/ASSIGNMENT.md).

**How it works:** hybrid search (keywords + local embeddings) finds candidates, one LLM call judges the ticket and picks
the sources that really answer it, and plain code decides routing, confidence and who may see what. Developer fixes are
never sent to the LLM. If the LLM is missing, slow or fails, rules take over, so every ticket gets a result.

## Setup

Python 3.10 or newer and a Gemini API key (the free tier is enough). Model: `gemini-3.5-flash-lite`.

```bash
git clone <this repository>
cd <repository folder>
pip install -r requirements.txt
cp .env.example .env      # then set CANDIDATE_NAME and GEMINI_API_KEY
```

The first `index` run downloads a small embedding model (about 130 MB). It runs on a CPU. If it is not available,
search falls back to keywords only. Set `SEARCH_MODE=bm25` to force that.

If the main model fails or takes longer than 4 seconds, `gemini-3.1-flash-lite` is asked as well and the first good reply
is used.

To use another model, change `LLM_PROVIDER` in `.env` to `groq` or `ollama`, or to `none` to run on rules only.
`LLM_MIN_INTERVAL` adds a pause between tickets for free tiers. The pause is not part of a ticket's latency.
Cost is the provider's published paid price for the tokens used, also when the free tier charges nothing.

## Commands

```bash
python -m solution index --tickets data/tickets/past_tickets.json
python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role developer --user dev_17 --assigned-to dev_17
```

`evaluate --details` also shows what was wrong for each ticket. Run the tests with `python -m unittest`; they need no API
key.

## See it working

| What | Command |
|---|---|
| Type in a ticket in the terminal | `python -m solution raise` |
| Compare keywords, embeddings and LLM | `python -m solution compare --gold data/tickets/practice_tickets.json` |
| Web page | `python -m streamlit run app.py` |
| MCP server for AI clients | `python -m solution.mcp_server` |

The web page and the MCP server need `pip install -r requirements-extras.txt`. A virtual environment is recommended.

To use the MCP server in Claude Desktop, add this to its configuration with your own paths:

```json
{"mcpServers": {"erp-support": {"command": "<path to python>", "args": ["-m", "solution.mcp_server"],
                                 "env": {"PYTHONPATH": "<path to this repository>"}}}}
```

It offers `search_knowledge_base` and `analyse_ticket`. An MCP client does not prove who is asking, so these tools show only
what support staff may see, never a developer fix.

## Results

Files in `results/` are written by `compare`. Quality numbers can move slightly between runs, because an LLM is involved.

- `practice_tickets.json`: the 20 official tickets. They were looked at while the rules and the prompt were being improved,
  so they are not a blind test.
- `dev_tickets.json`: 42 extra tickets in `tests/data/`, written for this project and also used for tuning.

## Code map

| File | Job |
|---|---|
| `solution/kb.py` | Builds the index: one document per past ticket, one per module note bullet |
| `solution/retrieval.py` | Hybrid search with scores scaled to 0..1, for the whole ticket and for each clause |
| `solution/embedder.py` | Local embedding model and cached vectors |
| `solution/decide.py` | Scope, clarity, sources, module and developer decisions |
| `solution/llm.py` | Client for Gemini, Groq or Ollama, with timeout, retry and cost |
| `solution/analyst.py` | The LLM prompt and the checks on its reply |
| `solution/answer.py` | Builds the public answer and the separate developer fix |
| `solution/privacy.py` | Leak check and role-based view |
| `solution/demo.py` | Terminal display for `raise`, `evaluate` and `compare` |
| `solution/tickets.py` | Creates and stores tickets raised by hand |
| `solution/mcp_server.py` | MCP tools |
| `app.py` | Web page |
| `solution/pipeline.py` | Runs the steps for one ticket; a failed ticket goes to a person |
| `tests/data/` | 42 extra test tickets, never added to the knowledge base |
