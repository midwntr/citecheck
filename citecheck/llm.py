"""Model clients: a deterministic offline mock and an optional HTTP adapter.

The mock is not a language model. It returns a fixed, clearly labelled marker
so that the offline pipeline is reproducible. The HTTP adapter speaks the
OpenAI-compatible ``/chat/completions`` shape and is configured only from
environment variables. No test ever constructs it.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass
from typing import Protocol


def estimate_tokens(text: str) -> int:
    """A cheap, documented approximation: roughly four characters per token."""
    return max(1, math.ceil(len(text) / 4))


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int

    @property
    def cost_usd(self, price_per_mtok: float = 0.0) -> float:
        return (self.input_tokens + self.output_tokens) / 1_000_000 * price_per_mtok


class ModelClient(Protocol):
    name: str

    def complete(self, prompt: str) -> Completion: ...


class MockClient:
    """Offline stand-in. It never pretends to reason; it echoes a marker."""

    name = "mock"

    def __init__(self, reply: str = "[mock-model] no language model is configured"):
        self.reply = reply

    def complete(self, prompt: str) -> Completion:
        return Completion(
            text=self.reply,
            input_tokens=estimate_tokens(prompt),
            output_tokens=estimate_tokens(self.reply),
        )


class OpenAICompatClient:
    """Optional real adapter for any OpenAI-compatible chat endpoint."""

    name = "openai-compatible"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        price_per_mtok: float | None = None,
        timeout: float = 30.0,
    ):
        self.base_url = (base_url or os.environ.get("CITECHECK_LLM_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("CITECHECK_LLM_API_KEY", "")
        self.model = model or os.environ.get("CITECHECK_LLM_MODEL", "")
        self.price_per_mtok = float(
            price_per_mtok
            if price_per_mtok is not None
            else os.environ.get("CITECHECK_PRICE_PER_MTOK", "0")
        )
        self.timeout = timeout

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def complete(self, prompt: str) -> Completion:
        if not self.configured:
            raise RuntimeError(
                "LLM adapter is not configured; set CITECHECK_LLM_BASE_URL, "
                "CITECHECK_LLM_API_KEY and CITECHECK_LLM_MODEL"
            )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:  # nosec - operator supplied
            payload = json.loads(response.read().decode("utf-8"))
        text = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage", {})
        return Completion(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", estimate_tokens(prompt))),
            output_tokens=int(usage.get("completion_tokens", estimate_tokens(text))),
        )


def build_model_client() -> ModelClient:
    """Use the real adapter only when fully configured, else the mock."""
    client = OpenAICompatClient()
    return client if client.configured else MockClient()
