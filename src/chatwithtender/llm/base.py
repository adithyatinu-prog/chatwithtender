"""Abstract LLM client interface, JSON extraction helpers, and provider factory."""

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from chatwithtender.config import Settings, get_settings
from chatwithtender.llm.prompts import JSON_REPAIR_PROMPT

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when an LLM provider call fails."""


class LLMClient(ABC):
    """Provider-agnostic interface for text/JSON generation."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Generate a completion string given system and user prompts."""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Generate and parse JSON, retrying once with a repair prompt on parse failure."""
        raw = self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
        )
        try:
            return parse_json_object(raw)
        except ValueError:
            repaired = self.generate(
                system_prompt=JSON_REPAIR_PROMPT,
                user_prompt=f"Invalid output:\n{raw}",
                max_tokens=max_tokens,
                temperature=0.0,
            )
            return parse_json_object(repaired)


def parse_json_object(raw: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM text."""
    text = raw.strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in LLM output.") from None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in LLM output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from LLM.")
    return parsed


def get_llm_client(
    settings: Settings | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> LLMClient:
    """Instantiate the configured LLMClient adapter."""
    cfg = settings or get_settings()
    provider = (provider_override or cfg.llm_provider).lower()
    model = model_override or cfg.llm_model

    if provider == "mock":
        from chatwithtender.llm.mock_client import MockLLMClient

        return MockLLMClient()
    if provider == "anthropic":
        from chatwithtender.llm.anthropic_client import AnthropicLLMClient

        return AnthropicLLMClient(
            api_key=cfg.anthropic_api_key,
            model=model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    if provider == "openai":
        from chatwithtender.llm.openai_client import OpenAILLMClient

        return OpenAILLMClient(
            api_key=cfg.openai_api_key,
            model=model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    if provider == "ollama":
        from chatwithtender.llm.ollama_client import OllamaLLMClient

        return OllamaLLMClient(
            host=cfg.ollama_host,
            model=model,
            timeout_seconds=cfg.llm_timeout_seconds,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")
