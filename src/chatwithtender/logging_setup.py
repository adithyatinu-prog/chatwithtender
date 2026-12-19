"""Structured logging setup with API-key redaction and request IDs."""

import logging
import re
from contextvars import ContextVar

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

_SECRET_PATTERN = re.compile(
    r"(sk-ant-[A-Za-z0-9\-_]+|sk-[A-Za-z0-9\-_]{16,}|Bearer\s+[A-Za-z0-9\-_\.]+)",
    re.IGNORECASE,
)


class RequestContextFilter(logging.Filter):
    """Inject request_id into log records and redact accidental secret patterns."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get("-")
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", record.msg)
        return True


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger for ChatWithTender."""
    logger = logging.getLogger("chatwithtender")
    if logger.handlers:
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | req=%(request_id)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    handler.addFilter(RequestContextFilter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger
