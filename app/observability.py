"""Privacy-first GlassFlow Rius observability aligned with ATLAS-Enterprise-AI."""

from __future__ import annotations

import logging
from typing import Any

import rius
from rius import SpanKind, observe, start_as_current_generation, start_as_current_span

from app.config import settings

logger = logging.getLogger(__name__)

_client: rius.GlassflowClient | None = None


def init_observability() -> rius.GlassflowClient | None:
    """Initialize Rius tracing once using .env settings."""
    global _client
    if _client is not None:
        return _client
    if not settings.RIUS_API_KEY or settings.RIUS_DISABLED:
        logger.info("Rius observability disabled (no key or RIUS_DISABLED=true).")
        return None
    try:
        _client = rius.init(
            api_key=settings.RIUS_API_KEY,
            service_name=settings.RIUS_SERVICE_NAME,
            disabled=settings.RIUS_DISABLED,
            capture_content=settings.RIUS_CAPTURE_CONTENT,
        )
        return _client
    except Exception as exc:
        logger.warning("Rius initialization failed; continuing without telemetry: %s", exc)
        return None


initialize = init_observability


def trace(name: str):
    """Simple decorator matching ATLAS-Enterprise-AI @trace(name)."""
    def decorate(fn):
        return observe(name=name, capture_input=False, capture_output=False)(fn)
    return decorate


def get_observability_status() -> dict[str, Any]:
    """Return current Rius configuration and initialization status."""
    return {
        "initialized": _client is not None,
        "service_name": settings.RIUS_SERVICE_NAME,
        "disabled": settings.RIUS_DISABLED,
        "capture_content": settings.RIUS_CAPTURE_CONTENT,
    }


def shutdown_observability() -> None:
    """Flush and shut down the Rius client if active."""
    global _client
    if _client is None:
        return
    try:
        _client.shutdown()
    except Exception as exc:
        logger.warning("Rius shutdown error: %s", exc)
    finally:
        _client = None


__all__ = [
    "SpanKind",
    "get_observability_status",
    "init_observability",
    "initialize",
    "observe",
    "shutdown_observability",
    "start_as_current_generation",
    "start_as_current_span",
    "trace",
]
