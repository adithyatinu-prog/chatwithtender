"""OpenAI LLM adapter with timeout and backoff."""

import time

from chatwithtender.llm.base import LLMClient, LLMError


class OpenAILLMClient(LLMClient):
    """Adapter for OpenAI Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        timeout_seconds: int = 60,
    ) -> None:
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not configured.")
        import openai

        self.model = model
        self._client = openai.OpenAI(api_key=api_key, timeout=float(timeout_seconds))

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Call OpenAI Chat Completions API with simple exponential backoff."""
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return (resp.choices[0].message.content or "").strip()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2:
                    time.sleep(1.5**attempt)
        raise LLMError(f"OpenAI request failed: {last_exc}") from last_exc
