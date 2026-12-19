"""FastAPI dependencies: settings, index manager, LLM client, auth, and rate limiting."""

import hmac
import re
import time
from collections import defaultdict, deque
from functools import lru_cache

from fastapi import Depends, Header, HTTPException, Request, status

from chatwithtender.config import Settings, get_settings
from chatwithtender.llm.base import LLMClient, get_llm_client
from chatwithtender.retrieval.hybrid import DocumentIndexManager

_DOC_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class InMemoryRateLimiter:
    """Simple sliding-window per-IP rate limiter."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_ip: str, limit_per_minute: int) -> None:
        """Raise HTTP 429 if client_ip exceeds limit_per_minute."""
        now = time.monotonic()
        window_start = now - 60.0
        bucket = self._hits[client_ip]
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= limit_per_minute:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please try again shortly.",
            )
        bucket.append(now)

    def reset(self) -> None:
        """Clear all recorded hits (useful in tests)."""
        self._hits.clear()


rate_limiter = InMemoryRateLimiter()


@lru_cache(maxsize=1)
def get_cached_settings() -> Settings:
    """Return cached Settings instance."""
    return get_settings()


def get_index_manager(
    settings: Settings = Depends(get_cached_settings),
) -> DocumentIndexManager:
    """Provide DocumentIndexManager configured from settings."""
    return DocumentIndexManager(settings=settings)


def get_llm(settings: Settings = Depends(get_cached_settings)) -> LLMClient:
    """Provide configured LLMClient."""
    return get_llm_client(settings=settings)


def validate_doc_id(doc_id: str) -> str:
    """Validate doc_id format to prevent path traversal."""
    if not _DOC_ID_RE.match(doc_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document ID format.",
        )
    return doc_id


def verify_api_key(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_cached_settings),
) -> None:
    """Enforce API key in production or whenever API_KEY is configured."""
    if settings.env == "production" and not settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server API_KEY is not configured for production.",
        )
    if settings.api_key and (
        not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


def enforce_rate_limit(
    request: Request,
    settings: Settings = Depends(get_cached_settings),
) -> None:
    """Apply per-IP rate limiting."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(client_ip, settings.rate_limit_per_minute)
