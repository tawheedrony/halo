"""Minimal OpenRouter chat client for the teacher model (stdlib only).

The key comes from OPENROUTER_API_KEY, else the repository's .env (Halo's convention), else
~/.config/openrouter/key. Token usage of every call is appended to a JSONL ledger, to report the data's cost.
"""

import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".config" / "openrouter" / "key"
REPO_ENV = Path(__file__).resolve().parents[2] / ".env"
MAX_ATTEMPTS = 6

_ledger_lock = threading.Lock()


def resolve_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and REPO_ENV.exists():
        for line in REPO_ENV.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError(f"No OpenRouter key: set OPENROUTER_API_KEY, or put it in {REPO_ENV} or {KEY_FILE}")
    return key


class Teacher:
    def __init__(self, model: str, ledger: Path, temperature: float = 0.7, max_tokens: int = 32000,
                 timeout: float = 600.0, reasoning_effort: str | None = None):
        self.model = model
        self.ledger = ledger
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self._key = resolve_api_key()

    def chat(self, messages: list[dict], tag: str = "", temperature: float | None = None) -> str:
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                   "temperature": self.temperature if temperature is None else temperature, "usage": {"include": True}}
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        body = json.dumps(payload).encode()
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        for attempt in range(MAX_ATTEMPTS):
            try:
                req = urllib.request.Request(API_URL, data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read())
                if "choices" not in data:
                    raise RuntimeError(str(data.get("error", data))[:300])
                self._record(data, tag)
                return data["choices"][0]["message"].get("content") or ""
            except (urllib.error.URLError, TimeoutError, RuntimeError, json.JSONDecodeError) as e:
                code = getattr(e, "code", None)
                if code in (400, 401, 402, 403) or attempt == MAX_ATTEMPTS - 1:
                    raise RuntimeError(f"OpenRouter call failed ({code}): {e}") from e
                time.sleep(min(60.0, 2.0 ** attempt + random.random()))
        raise AssertionError("unreachable")

    def _record(self, data: dict, tag: str) -> None:
        usage = data.get("usage") or {}
        row = {"t": time.time(), "model": data.get("model", self.model), "tag": tag,
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "cost": usage.get("cost")}
        with _ledger_lock, self.ledger.open("a") as f:
            f.write(json.dumps(row) + "\n")
