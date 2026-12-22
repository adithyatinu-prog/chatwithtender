"""Application configuration via pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["development", "production"] = "development"
    api_key: str = ""

    # LLM
    llm_provider: Literal["anthropic", "openai", "ollama", "mock"] = "ollama"
    llm_model: str = "llama3.1:8b"
    abstention_gate: Literal["lexical", "off"] | None = None
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    ollama_host: str = "http://localhost:11434"
    llm_timeout_seconds: int = Field(default=60, ge=5, le=300)

    # Embeddings & Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    top_k_retrieve: int = Field(default=20, ge=1, le=100)
    top_k_final: int = Field(default=6, ge=1, le=30)
    enable_rerank: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Ingestion
    enable_ocr: bool = False
    max_upload_mb: int = Field(default=50, ge=1, le=200)
    max_pages: int = Field(default=300, ge=1, le=2000)
    max_extracted_chars: int = Field(default=5_000_000, ge=10_000)

    # Storage & Lifecycle
    storage_dir: Path = Path("./storage")
    retention_hours: int = Field(default=0, ge=0)

    # API Security
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    rate_limit_per_minute: int = Field(default=30, ge=1, le=1000)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    @property
    def effective_abstention_gate(self) -> Literal["lexical", "off"]:
        """Return ABSTENTION_GATE (defaults to lexical for mock, off for live LLMs)."""
        if self.abstention_gate is not None:
            return self.abstention_gate
        return "lexical" if self.llm_provider == "mock" else "off"


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
