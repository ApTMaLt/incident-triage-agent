"""Lightweight request correlation context and stage timing observability helpers."""

import logging
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


def generate_request_id() -> str:
    """Generate a short correlation identifier for tracing a single request."""
    return uuid.uuid4().hex[:12]


class RequestIdLogFilter(logging.Filter):
    """Attach the current correlation request_id to every emitted log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure application logging with request_id correlation field."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | req=%(request_id)s | %(name)s | %(message)s")
        )
        handler.addFilter(RequestIdLogFilter())
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            if not any(isinstance(flt, RequestIdLogFilter) for flt in handler.filters):
                handler.addFilter(RequestIdLogFilter())
    root_logger.setLevel(level)
    # Prevent httpx/httpcore from logging raw Telegram Bot API URLs containing bot tokens.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


@contextmanager
def log_stage_duration(logger: logging.Logger, stage_name: str) -> Generator[None, None, None]:
    """Measure and log elapsed time in milliseconds for a pipeline stage."""
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info("Stage '%s' completed in %.1f ms", stage_name, elapsed_ms)
