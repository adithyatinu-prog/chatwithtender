"""Anthropic Claude LLM adapter with timeout and backoff."""

import time

from chatwithtender.llm.base import LLMClient, LLMError


class AnthropicLLMClient(LLMClient):
    """Adapter for Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-5-sonnet-latest",
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not configured.")
        import anthropic

        self.model = model
        self._client = anthropic.Anthropic(api_key=api_key, timeout=float(timeout_seconds))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Call Anthropic Messages API with simple exponential backoff."""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                parts = [
                    getattr(block, "text", "")
                    for block in resp.content
                    if getattr(block, "type", "") == "text"
                ]
                return "\n".join(parts).strip()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5**attempt)
        raise LLMError(f"Anthropic request failed: {last_exc}") from last_exc
