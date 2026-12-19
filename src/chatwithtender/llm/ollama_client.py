"""Ollama local LLM adapter over HTTP."""

import httpx

from chatwithtender.llm.base import LLMClient, LLMError


class OllamaLLMClient(LLMClient):
    """Adapter for local Ollama server."""

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        timeout_seconds: int = 60,
    ) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> str:
        """Call Ollama /api/chat endpoint."""
        url = f"{self.host}/api/chat"
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=float(self.timeout_seconds)) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return str(data.get("message", {}).get("content", "")).strip()
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Ollama request failed: {exc}") from exc
