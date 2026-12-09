"""Provider adapters for structured paper extraction.

Both adapters return text containing the shared extraction JSON contract. The
core pipeline then validates that JSON before any Alpha generation.
"""

from __future__ import annotations

import json
import os
from urllib.parse import urlparse
from dataclasses import dataclass
from typing import Any

import requests

from .structured_extract import EXTRACTION_SCHEMA


@dataclass
class ProviderConfig:
    provider: str
    model: str
    api_key: str
    timeout_seconds: int = 180


class ProviderError(RuntimeError):
    pass


class OpenAIResponsesProvider:
    def __init__(self, config: ProviderConfig):
        self.config = config

    def generate(self, prompt: str) -> str:
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.config.model,
                "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "paper_alpha_extraction",
                        "strict": True,
                        "schema": EXTRACTION_SCHEMA,
                    }
                },
            },
            timeout=self.config.timeout_seconds,
        )
        return _openai_text(response)


class MistralChatProvider:
    def __init__(self, config: ProviderConfig):
        self.config = config

    def generate(self, prompt: str) -> str:
        response = requests.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.config.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": "Return only valid JSON matching the requested schema."},
                    {"role": "user", "content": prompt},
                ],
                "response_format": {"type": "json_object"},
            },
            timeout=self.config.timeout_seconds,
        )
        return _mistral_text(response)


class OllamaProvider:
    """Local Ollama JSON generation for the existing extraction contract."""

    def __init__(self, config: ProviderConfig, base_url: str = "http://127.0.0.1:11434"):
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ProviderError("Ollama must use a local HTTP endpoint.")
        self.config = config
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str) -> str:
        return self._request(prompt, EXTRACTION_SCHEMA)

    def propose_expression(self, prompt: str) -> str:
        payload = json.loads(self._request(prompt, {
            "type": "object", "properties": {"expression": {"type": "string"}},
            "required": ["expression"], "additionalProperties": False,
        }))
        expression = payload.get("expression")
        if not isinstance(expression, str):
            raise ProviderError("Local model did not return an expression string.")
        return expression.strip()

    def _request(self, prompt: str, output_schema: dict[str, Any]) -> str:
        try:
            response = requests.post(
                self.base_url + "/api/generate",
                json={"model": self.config.model, "prompt": prompt, "format": output_schema, "stream": False,
                      "keep_alive": 0,
                      "options": {"temperature": 0, "num_thread": 2, "num_ctx": 4096,
                                  "num_predict": 1024 if output_schema is EXTRACTION_SCHEMA else 128}},
                timeout=self.config.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise ProviderError(f"Local Ollama request failed: {exc}") from exc
        payload = _json_response(response)
        content = payload.get("response")
        if not isinstance(content, str):
            raise ProviderError("Ollama response did not contain generated text.")
        return content


def provider_from_environment(name: str, model: str | None = None, api_key: str | None = None):
    normalized = name.lower()
    if normalized == "ollama":
        return OllamaProvider(
            ProviderConfig(provider="ollama", model=model or "qwen2.5:1.5b", api_key=""),
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        )
    if normalized == "openai":
        resolved_api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not resolved_api_key:
            raise ProviderError("OPENAI_API_KEY is not set.")
        return OpenAIResponsesProvider(
            ProviderConfig(provider="openai", model=model or "gpt-6.1-sol", api_key=resolved_api_key)
        )
    if normalized == "mistral":
        resolved_api_key = api_key or os.environ.get("MISTRAL_API_KEY", "")
        if not resolved_api_key:
            raise ProviderError("MISTRAL_API_KEY is not set.")
        return MistralChatProvider(
            ProviderConfig(provider="mistral", model=model or "mistral-large-latest", api_key=resolved_api_key)
        )
    raise ProviderError(f"Unsupported provider: {name}. Use openai, mistral, or ollama.")


def _json_response(response: requests.Response) -> dict[str, Any]:
    if not response.ok:
        raise ProviderError(f"Provider request failed ({response.status_code}): {response.text[:500]}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise ProviderError("Provider returned non-JSON HTTP content.") from exc
    if not isinstance(payload, dict):
        raise ProviderError("Provider returned an unexpected response shape.")
    return payload


def _openai_text(response: requests.Response) -> str:
    payload = _json_response(response)
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    for item in payload.get("output", []):
        for content in item.get("content", []):
            if content.get("type") in {"output_text", "text"} and isinstance(content.get("text"), str):
                return content["text"]
    raise ProviderError("OpenAI response did not contain output text.")


def _mistral_text(response: requests.Response) -> str:
    payload = _json_response(response)
    choices = payload.get("choices", [])
    if choices and isinstance(choices[0].get("message", {}).get("content"), str):
        return choices[0]["message"]["content"]
    raise ProviderError("Mistral response did not contain message content.")
