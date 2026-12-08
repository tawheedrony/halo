"""Minimal OpenAI-compatible chat client for the teacher model (stdlib only): OpenRouter, Nebius Token Factory or a
local server such as vLLM (`local`, which needs --base-url and no key).

A hosted provider's key comes from its environment variable, else the repository's .env (Halo's convention), else
~/.config/<provider>/key. Token usage of every call is appended to a JSONL ledger, to report the data's cost.
"""

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ENV = Path(__file__).resolve().parents[2] / ".env"
MAX_ATTEMPTS = 6

_ledger_lock = threading.Lock()


@dataclass(frozen=True)
class Provider:
    url: str
    key_env: str


PROVIDERS = {
    "openrouter": Provider("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "nebius": Provider("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
    "local": Provider("", ""),
}


def resolve_api_key(provider: str) -> str:
    env = PROVIDERS[provider].key_env
    if not env:
        return "local"
    key_file = Path.home() / ".config" / provider / "key"
    key = os.environ.get(env, "").strip()
    if not key and REPO_ENV.exists():
        for line in REPO_ENV.read_text().splitlines():
            if line.startswith(f"{env}="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    if not key:
        raise RuntimeError(f"No {provider} key: set {env}, or put it in {REPO_ENV} or {key_file}")
    return key


class Teacher:
    def __init__(
        self,
        model: str,
        ledger: Path,
        temperature: float = 0.7,
        max_tokens: int = 32000,
        timeout: float = 600.0,
        reasoning_effort: str | None = None,
        provider: str = "openrouter",
        base_url: str | None = None,
    ):
        if provider == "local" and not base_url:
            raise ValueError("provider 'local' needs base_url, e.g. http://host:8000/v1")
        self.model = model
        self.provider = provider
        self.url = base_url.rstrip("/") + "/chat/completions" if base_url else PROVIDERS[provider].url
        self.ledger = ledger
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._key = resolve_api_key(provider)

    def chat(self, messages: list[dict], tag: str = "", temperature: float | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if self.provider == "openrouter":
            payload["usage"] = {"include": True}
            if self.reasoning_effort:
                payload["reasoning"] = {"effort": self.reasoning_effort}
        elif self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        body = json.dumps(payload).encode()
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        for attempt in range(MAX_ATTEMPTS):
            try:
                req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                if "choices" not in data:
                    raise RuntimeError(str(data.get("error", data))[:300])
                self._record(data, tag)
                return data["choices"][0]["message"].get("content") or ""
            except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as e:
                code = getattr(e, "code", None)
                if code in (400, 401, 402, 403) or attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(f"{self.provider} call failed ({code}): {e}") from e
                time.sleep(min(60.0, 2.0**attempt + random.random()))
        raise AssertionError("unreachable")

    def _record(self, data: dict, tag: str) -> None:
        usage = data.get("usage") or {}
        row = {
            "t": time.time(),
            "provider": self.provider,
            "model": data.get("model", self.model),
            "tag": tag,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost": usage.get("cost"),
        }
        with _ledger_lock, self.ledger.open("a") as f:
            f.write(json.dumps(row) + "\n")
