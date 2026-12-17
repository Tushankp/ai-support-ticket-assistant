"""One small client for any provider with an OpenAI-style chat endpoint (Gemini, Groq, Ollama)."""
import hashlib
import json
import logging
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

from . import config

log = logging.getLogger(__name__)

# name: (url, variable that holds the key, default model, backup model)
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY",
               "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "openai/gpt-oss-120b",
             "openai/gpt-oss-20b"),
    "ollama": ("http://localhost:11434/v1/chat/completions", None, "qwen2.5:3b", None),
}
# Published paid-tier price in USD per 1M tokens (input, output), read on 2026-12-17.
PRICES = {"gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.1-flash-lite": (0.25, 1.50),
          "openai/gpt-oss-120b": (0.33, 0.71), "openai/gpt-oss-20b": (0.17, 0.36)}


class LLMError(Exception):
    pass


@dataclass
class Reply:
    data: dict
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float      # time of the real call, also when the reply comes from the development cache
    model: str = ""     # the model that answered


class LLM:
    def __init__(self, provider: str, model: str | None = None):
        self.provider = provider
        self.url, key_name, default, backup = PROVIDERS[provider]
        self.model = model or default
        self.backup = os.environ.get("LLM_BACKUP_MODEL") or (backup if self.model == default else None)
        self.key = os.environ.get(key_name, "") if key_name else ""
        self.interval = float(os.environ.get("LLM_MIN_INTERVAL") or 0)
        self.cache = config.ROOT / "runs" / "llm_cache" if os.environ.get("LLM_CACHE") == "1" else None
        self._last_call = 0.0
        if provider != "ollama" and self.model not in PRICES:
            log.warning("No price known for %s, so cost is reported as 0", self.model)

    def pace(self) -> None:
        """Free tiers allow few calls per minute. Called between tickets, before the ticket's clock starts."""
        wait = self.interval - (time.monotonic() - self._last_call)
        if self._last_call and wait > 0:
            time.sleep(wait)

    def ask(self, system: str, user: str, schema: dict, timeout: float = config.LLM_TIMEOUT) -> Reply:
        body = {"model": self.model, "temperature": 0, "response_format": {
                    "type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        path = None
        if self.cache:
            path = self.cache / (hashlib.sha256(json.dumps(body).encode()).hexdigest() + ".json")
            if path.exists():
                return Reply(**json.loads(path.read_text(encoding="utf-8")))
        start = time.perf_counter()
        raw, model = self._post(body, timeout)
        try:
            data = json.loads(raw["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("reply was not valid JSON") from exc
        if not isinstance(data, dict):
            raise LLMError("reply was not a JSON object")
        usage = raw.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens") or 0)
        # total - prompt also counts hidden thinking tokens, which are billed as output
        tokens_out = max(int(usage.get("completion_tokens") or 0), int(usage.get("total_tokens") or 0) - tokens_in)
        price_in, price_out = PRICES.get(model, (0.0, 0.0)) if self.provider != "ollama" else (0.0, 0.0)
        reply = Reply(data, tokens_in, tokens_out, (tokens_in * price_in + tokens_out * price_out) / 1e6,
                      time.perf_counter() - start, model)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(reply.__dict__), encoding="utf-8")
        return reply

    def _post(self, body: dict, timeout: float) -> tuple[dict, str]:
        """Ask the main model. If it fails or is slow, also ask the backup model and take the first good reply.

        When both answer, only the reply we use is counted in the cost.
        """
        deadline = time.monotonic() + timeout
        self._last_call = time.monotonic()
        pool = ThreadPoolExecutor(max_workers=2)
        try:
            waiting = {pool.submit(self._call, body, self.model, timeout)}
            backup_after = config.LLM_BACKUP_AFTER if self.provider != "ollama" else timeout
            asked_backup, error = False, "timeout"
            while waiting or not asked_backup:
                left = deadline - time.monotonic()
                if left < 0.5:
                    break
                done, waiting = wait(waiting, timeout=left if asked_backup else min(left, backup_after),
                                     return_when=FIRST_COMPLETED)
                for future in done:
                    reply, model, problem, can_retry = future.result()
                    if reply is not None:
                        return reply, model
                    error = problem
                    if not can_retry:
                        raise LLMError(error)
                if not asked_backup:
                    asked_backup = True
                    left = deadline - time.monotonic()
                    if left >= 1:
                        waiting.add(pool.submit(self._call, body, self.backup or self.model, left))
            raise LLMError(error)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _call(self, body: dict, model: str, timeout: float) -> tuple[dict | None, str, str, bool]:
        """One request. Returns (reply, model, problem, can another attempt help)."""
        import httpx
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            r = httpx.post(self.url, headers=headers, json={**body, "model": model}, timeout=timeout)
            if r.status_code == 200:
                return r.json(), model, "", True
            return None, model, f"HTTP {r.status_code}", r.status_code in (404, 429, 500, 502, 503, 504)
        except (httpx.HTTPError, ValueError) as exc:
            return None, model, type(exc).__name__, True    # no details: they could contain headers


def from_env() -> LLM | None:
    """The configured model, or None to run on rules only."""
    provider = (os.environ.get("LLM_PROVIDER") or "gemini").lower()
    if provider == "none":
        return None
    if provider not in PROVIDERS:
        log.warning("Unknown LLM_PROVIDER %r, running on rules only", provider)
        return None
    llm = LLM(provider, os.environ.get("LLM_MODEL") or None)
    if provider != "ollama" and not llm.key:
        log.warning("No %s in .env, running on rules only", PROVIDERS[provider][1])
        return None
    return llm
