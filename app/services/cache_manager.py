"""
Cache Manager - Gemini explicit context caching lifecycle.

Cache names are persisted by the caller and forwarded in chat requests.
A bounded-by-expiration process-local index avoids duplicate provider caches;
losing it only creates a replacement provider cache, never recompiles memory.
"""

import asyncio
import hashlib
import logging
import time
from weakref import WeakValueDictionary

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Gemini Pro requires 4,096+ tokens to create a cache; ~4 chars per token
# is a conservative estimate. Below this the storage cost outweighs the
# savings from cheaper cached reads, so we skip caching and send inline.
MIN_CHARS_FOR_CACHE = 16_000
IMPLICIT_CACHE_ONLY_MODELS = frozenset({"gemini-4-argon", "gemini-4-hydrogen"})


class CacheManager:
    """Creates and cleans up Gemini CachedContent resources."""

    def __init__(
        self,
        raw_client: genai.Client,
        model: str,
        default_ttl: str = "900s",
        grounding_enabled: bool = True,
    ):
        # Uses the raw genai.Client (not the PostHog wrapper) because the
        # PostHog AsyncClient does not expose the .caches API.
        self._client = raw_client
        self._model = model
        self._ttl = default_ttl
        self._grounding_enabled = grounding_enabled
        self._recent: dict[tuple[str, str], tuple[str, float]] = {}
        self._create_locks = WeakValueDictionary()

    @property
    def model_name(self):
        return self._model

    @property
    def ttl_seconds(self):
        return float(self._ttl.removesuffix("s"))

    async def create_compilation_cache(
        self,
        user_id: str,
        compilation_text: str,
    ) -> tuple[str | None, str]:
        """Create a Gemini cache for the user's compilation.

        Returns (cache_name, skip_reason). cache_name is None when creation
        was skipped or failed. Models with explicit caching may also skip
        when the compilation is too small or cache creation fails.
        """
        if self._model in IMPLICIT_CACHE_ONLY_MODELS:
            return None, "implicit_cache_only"

        if len(compilation_text) < MIN_CHARS_FOR_CACHE:
            logger.info(
                "Skipping cache creation for user=%s: compilation too small (%d chars, min %d)",
                user_id,
                len(compilation_text),
                MIN_CHARS_FOR_CACHE,
            )
            return None, "compilation_too_small"

        # Repeated hydrate requests renew provider storage, not the compiler.
        # Serialize creation to avoid duplicate upstream caches for the same text.
        key = (user_id, hashlib.sha256(compilation_text.encode()).hexdigest())
        lock = self._create_locks.setdefault(key, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            self._recent = {k: v for k, v in self._recent.items() if v[1] > now}
            if key in self._recent:
                return self._recent[key][0], ""
            name, reason = await self._create_cache(user_id, compilation_text)
            if name:
                # The configured lifecycle uses seconds; stop reusing before expiry.
                ttl = max(0, self.ttl_seconds / 2)
                self._recent[key] = (name, now + ttl)
            return name, reason

    async def _create_cache(self, user_id, compilation_text):

        try:
            cache_config: dict = {
                "display_name": f"compilation_{user_id}",
                "system_instruction": compilation_text,
                "ttl": self._ttl,
            }
            if self._grounding_enabled:
                cache_config["tools"] = [types.Tool(google_search=types.GoogleSearch())]
            cache = await self._client.aio.caches.create(
                model=self._model,
                config=types.CreateCachedContentConfig(**cache_config),
            )
        except Exception as e:
            logger.warning(
                "Failed to create Gemini cache for user=%s (model=%s, chars=%d, ttl=%s): %s: %s",
                user_id,
                self._model,
                len(compilation_text),
                self._ttl,
                type(e).__name__,
                e,
            )
            return None, "creation_failed"

        logger.info(
            "Created Gemini cache for user=%s: name=%s, chars=%d, ttl=%s",
            user_id,
            cache.name,
            len(compilation_text),
            self._ttl,
        )
        return cache.name, ""

    async def invalidate_by_name(self, cache_name: str) -> None:
        """Best-effort delete of a cache by its resource name."""
        self._recent = {k: v for k, v in self._recent.items() if v[0] != cache_name}
        try:
            await self._client.aio.caches.delete(name=cache_name)
            logger.info("Deleted Gemini cache %s", cache_name)
        except Exception as e:
            logger.debug(
                "Failed to delete cache %s (likely already gone): %s",
                cache_name,
                e,
            )

    async def refresh_ttl(self, cache_name: str) -> None:
        """Best-effort TTL refresh so active users don't hit expiration.

        Gemini caches expire by wallclock regardless of usage. Call this
        after a successful cache hit to push the expiration window forward.
        """
        try:
            await self._client.aio.caches.update(
                name=cache_name,
                config=types.UpdateCachedContentConfig(ttl=self._ttl),
            )
            logger.debug(
                "Refreshed TTL for cache %s to %s",
                cache_name,
                self._ttl,
            )
        except Exception as e:
            logger.debug(
                "Failed to refresh TTL for cache %s: %s",
                cache_name,
                e,
            )
