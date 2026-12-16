"""
Gemini backend failover state and error classification.

Allows Synapse Cortex to use a Google AI Studio API key (e.g. prepaid monthly
developer credits) as the primary chat/cache backend while automatically falling
back to Vertex AI when credits are depleted or AI Studio returns a quota/billing
or availability error.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import httpx

logger = logging.getLogger(__name__)

# The chat selector and its Flash fallback use Vertex directly, even when
# an optional AI Studio client is configured for other workloads.
VERTEX_CHAT_MODELS = frozenset(
    {"gemini-4-carbon", "gemini-4-neon", "gemini-3.1-pro-preview", "gemini-3-flash-preview"}
)

_QUOTA_OR_BILLING_KEYWORDS = (
    "prepayment",
    "payment required",
    "credits are depleted",
    "billing",
    "credit",
    "quota",
    "resource_exhausted",
    "spend limit",
)


def is_vertex_cache_name(cache_name: str | None) -> bool:
    """Vertex cache names start with 'projects/'; AI Studio uses 'cachedContents/'."""
    return bool(cache_name and cache_name.startswith("projects/"))


def extract_genai_status_code(exc: Exception) -> int | None:
    """Extract an HTTP status code from google-genai APIError or httpx errors."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and 100 <= code <= 599:
        return code

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and 100 <= status_code <= 599:
        return status_code

    response = getattr(exc, "response", None)
    if response is not None:
        for attr in ("status_code", "status"):
            val = getattr(response, attr, None)
            if isinstance(val, int) and 100 <= val <= 599:
                return val

    return None


def is_primary_fallback_error(exc: Exception) -> tuple[bool, bool]:
    """Decide whether a primary AI Studio error should fail over to Vertex AI.

    Returns ``(should_fallback, trigger_cooldown)``:
      - ``should_fallback``: retry this request immediately on the fallback Vertex client.
      - ``trigger_cooldown``: keep routing new requests directly to Vertex until cooldown
        expires (used for depleted credits / billing / auth failures, not transient blips).
    """
    status_code = extract_genai_status_code(exc)
    message = str(exc).lower()

    if status_code == 402:
        return True, True
    if status_code in (401, 403):
        return True, True
    if status_code == 429:
        if any(keyword in message for keyword in _QUOTA_OR_BILLING_KEYWORDS):
            return True, True
        return True, False
    if status_code == 404:
        return True, False
    if status_code is not None and status_code >= 500:
        return True, False

    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True, False

    if (
        "prepayment" in message
        or "payment required" in message
        or "credits are depleted" in message
        or ("billing" in message and ("disabled" in message or "exhausted" in message))
    ):
        return True, True

    return False, False


class GeminiBackendFailover:
    """Process-local circuit breaker for primary AI Studio -> fallback Vertex AI."""

    def __init__(
        self,
        cooldown_seconds: float = 21600.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._cooldown_until: float = 0.0
        self._last_reason: str = ""

    @property
    def cooldown_seconds(self) -> float:
        return self._cooldown_seconds

    def primary_available(self) -> bool:
        """Return True when the primary AI Studio backend should be attempted."""
        if self._cooldown_until <= 0.0:
            return True
        return self._clock() >= self._cooldown_until

    def mark_primary_exhausted(self, reason: str = "") -> None:
        """Temporarily route traffic to Vertex AI after a billing/quota failure."""
        self._last_reason = reason
        self._cooldown_until = self._clock() + self._cooldown_seconds
        logger.warning(
            "Primary AI Studio backend unavailable (%s); falling back to Vertex AI for %.0fs",
            reason or "unspecified",
            self._cooldown_seconds,
        )

    def mark_primary_healthy(self) -> None:
        """Clear any prior cooldown once a primary AI Studio call succeeds."""
        if self._cooldown_until > 0.0:
            logger.info("Primary AI Studio backend recovered; resuming primary routing")
            self._cooldown_until = 0.0
            self._last_reason = ""
