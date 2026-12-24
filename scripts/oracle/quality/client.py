"""One chat request to a server on loopback, and what is kept of its answer."""

from __future__ import annotations

import json
import secrets
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from items import asked

SETTINGS = Path.home() / "Library" / "Application Support" / "LLMBar" / "settings.json"
LLMBAR_PORT = 8080
LLMBAR_MODEL = "local/qwen4-m6"
TIMEOUT_S = 1800
LOADING_S = 300
MAX_TOKENS = 8192
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
MODES = {"think": True, "plain": False}


@dataclass(frozen=True)
class Server:
    port: int
    model: str
    key: str = ""

    @classmethod
    def llmbar(cls) -> Server:
        """splash-m1 behind LLMBar. Its key is read here and never printed or stored."""
        return cls(LLMBAR_PORT, LLMBAR_MODEL, json.loads(SETTINGS.read_text())["apiKey"])

    def post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        request = urllib.request.Request(url, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.load(response)

    def ready(self) -> None:
        """Waits for a real answer: LLMBar starts its model on it, and models list before they load."""
        request = {**body(self.model, asked("Say hi."), [], "plain", 1), "max_tokens": 8}
        deadline = time.monotonic() + LOADING_S
        while True:
            try:
                self.post(request)
                return
            except urllib.error.HTTPError as error:
                error.close()
                if error.code != HTTPStatus.SERVICE_UNAVAILABLE or time.monotonic() > deadline:
                    raise
            time.sleep(2)

    def ask(self, messages: list[dict], tools: list[dict], mode: str, seed: int) -> dict:
        """The answer's record; a refused request is one too, a server that is gone ends the run."""
        started = time.monotonic()
        try:
            response = self.post(body(self.model, messages, tools, mode, seed))
        except urllib.error.HTTPError as error:
            with error:
                return {"error": f"HTTP {error.code}: {error.read().decode(errors='replace')[:500]}"}
        return {**record(response), "seconds": round(time.monotonic() - started, 1)}


def body(model: str, messages: list[dict], tools: list[dict], mode: str, seed: int) -> dict:
    """A request with the model's own sampling defaults, and a salt that keeps it on its own."""
    request = {
        "model": model,
        "messages": messages,
        **SAMPLING,
        "seed": seed,
        "max_tokens": MAX_TOKENS,
        "chat_template_kwargs": {"enable_thinking": MODES[mode]},
        "cache_salt": secrets.token_hex(16),
    }
    if tools:
        request["tools"] = tools
    return request


def record(response: dict) -> dict:
    choice = response["choices"][0]
    message = choice["message"]
    calls = [call["function"] for call in message.get("tool_calls") or []]
    return {
        "text": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
        "calls": [{"name": call["name"], "arguments": call["arguments"]} for call in calls],
        "finish": choice["finish_reason"],
        "tokens": response["usage"]["completion_tokens"],
    }
