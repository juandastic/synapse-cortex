"""Unit tests for primary AI Studio -> fallback Vertex AI failover."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.core.gemini_failover import (
    GeminiBackendFailover,
    extract_genai_status_code,
    is_primary_fallback_error,
    is_vertex_cache_name,
)
from app.schemas.models import ChatCompletionRequest, ChatMessage
from app.services.cache_manager import MIN_CHARS_FOR_CACHE, CacheManager
from app.services.generation import GenerationService


class _FakeAPIError(Exception):
    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code} {message}")


def _chunk(text: str, *, cached_tokens: int | None = None):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
        usage_metadata=SimpleNamespace(
            prompt_token_count=20,
            candidates_token_count=5,
            total_token_count=25,
            cached_content_token_count=cached_tokens,
            thoughts_token_count=None,
        ),
    )


def _stream_client(behavior):
    """Build a minimal fake raw genai client whose generate_content_stream runs `behavior`."""
    calls: list[dict] = []

    async def generate_content_stream(**kwargs):
        calls.append(kwargs)
        result = behavior(kwargs)
        if isinstance(result, Exception):
            raise result

        async def _iter():
            for item in result:
                if isinstance(item, Exception):
                    raise item
                yield item

        return _iter()

    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=generate_content_stream))
    )
    return client, calls


def _chat_request(
    *,
    model: str = "gemini-2.5-pro",
    compilation: str | None = "Memory context.",
    cache_name: str | None = None,
) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        provider="vertex",
        messages=[ChatMessage(role="user", content="Hola")],
        user_id="user-1",
        compilation=compilation,
        cache_name=cache_name,
    )


async def _collect_sse_text(
    service: GenerationService, req: ChatCompletionRequest, cache_manager=None
):
    chunks = []
    async for raw in service.stream_chat_completion(req, cache_manager=cache_manager):
        chunks.append(raw)
    texts = []
    errors = []
    for raw in chunks:
        if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
            continue
        payload = json.loads(raw[len("data: ") :])
        if "error" in payload:
            errors.append(payload["error"])
        for choice in payload.get("choices", []):
            content = choice.get("delta", {}).get("content")
            if content:
                texts.append(content)
    return "".join(texts), errors


def test_error_classification_rules():
    assert is_primary_fallback_error(
        _FakeAPIError(402, "Your prepayment credits are depleted.")
    ) == (True, True)
    assert is_primary_fallback_error(_FakeAPIError(403, "API key expired")) == (True, True)
    assert is_primary_fallback_error(_FakeAPIError(429, "Quota exceeded")) == (True, True)
    assert is_primary_fallback_error(_FakeAPIError(429, "Too many requests")) == (True, False)
    assert is_primary_fallback_error(_FakeAPIError(404, "Model not found")) == (True, False)
    assert is_primary_fallback_error(_FakeAPIError(503, "Service unavailable")) == (True, False)
    assert is_primary_fallback_error(_FakeAPIError(400, "INVALID_ARGUMENT")) == (False, False)
    assert extract_genai_status_code(_FakeAPIError(402, "Payment required")) == 402
    assert is_vertex_cache_name("projects/123/locations/global/cachedContents/abc") is True
    assert is_vertex_cache_name("cachedContents/abc") is False


async def test_chat_models_use_vertex_even_when_ai_studio_is_available():
    primary, primary_calls = _stream_client(lambda _: [_chunk("studio")])
    vertex, vertex_calls = _stream_client(lambda _: [_chunk("vertex")])
    service = GenerationService(vertex, primary_client=primary)

    for model in (
        "gemini-4-carbon",
        "gemini-4-neon",
        "gemini-3.1-pro-preview",
        "gemini-3-flash-preview",
    ):
        req = _chat_request(model=model, cache_name="cachedContents/old-studio-cache")
        assert await _collect_sse_text(service, req) == ("vertex", [])
        assert vertex_calls[-1]["model"] == model
        assert vertex_calls[-1]["config"].cached_content is None
        assert "Memory context." in vertex_calls[-1]["contents"][0].parts[0].text
    assert not primary_calls


async def test_preview_cache_is_created_and_used_on_vertex():
    primary, primary_calls = _stream_client(lambda _: [_chunk("studio")])
    vertex, vertex_calls = _stream_client(lambda _: [_chunk("vertex")])
    name = "projects/123/locations/global/cachedContents/preview"
    vertex.aio.caches = SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(name=name)))
    primary.aio.caches = SimpleNamespace(create=AsyncMock())
    model = "gemini-3.1-pro-preview"
    manager = CacheManager(vertex, model, primary_client=primary)
    assert await manager.create_compilation_cache("u", "x" * MIN_CHARS_FOR_CACHE) == (name, "")
    primary.aio.caches.create.assert_not_awaited()
    vertex.aio.caches.create.assert_awaited_once()
    service = GenerationService(vertex, primary_client=primary)
    req = _chat_request(model=model, cache_name=name)
    assert await _collect_sse_text(service, req) == ("vertex", [])
    assert vertex_calls[0]["config"].cached_content == name
    assert not primary_calls


async def test_402_depleted_credits_fails_over_and_triggers_cooldown_then_recovers():
    now = [1000.0]
    failover = GeminiBackendFailover(cooldown_seconds=3600, clock=lambda: now[0])

    primary_error = [_FakeAPIError(402, "Your prepayment credits are depleted.")]
    primary_client, primary_calls = _stream_client(
        lambda _: primary_error[0] if primary_error[0] else [_chunk("from-ai-studio")]
    )
    vertex_client, vertex_calls = _stream_client(lambda _: [_chunk("from-vertex")])

    service = GenerationService(
        vertex_client,
        grounding_enabled=True,
        primary_client=primary_client,
        failover=failover,
    )

    # 1. Primary raises 402 -> immediate transparent fallback to Vertex + cooldown active.
    text, errors = await _collect_sse_text(service, _chat_request())
    assert text == "from-vertex"
    assert errors == []
    assert len(primary_calls) == 1
    assert len(vertex_calls) == 1
    assert not failover.primary_available()

    # 2. During cooldown -> goes straight to Vertex without hitting primary.
    now[0] += 600.0
    text, errors = await _collect_sse_text(service, _chat_request())
    assert text == "from-vertex"
    assert errors == []
    assert len(primary_calls) == 1
    assert len(vertex_calls) == 2

    # 3. After cooldown elapses and credits return -> resumes primary AI Studio.
    now[0] += 3600.0
    primary_error[0] = None
    assert failover.primary_available()
    text, errors = await _collect_sse_text(service, _chat_request())
    assert text == "from-ai-studio"
    assert errors == []
    assert len(primary_calls) == 2
    assert len(vertex_calls) == 2


async def test_transient_503_falls_back_without_cooldown():
    failover = GeminiBackendFailover(cooldown_seconds=3600)
    primary_client, primary_calls = _stream_client(
        lambda _: [_FakeAPIError(503, "Backend overloaded")]
    )
    vertex_client, vertex_calls = _stream_client(lambda _: [_chunk("vertex-ok")])

    service = GenerationService(
        vertex_client,
        grounding_enabled=False,
        primary_client=primary_client,
        failover=failover,
    )

    text, errors = await _collect_sse_text(service, _chat_request())
    assert text == "vertex-ok"
    assert errors == []
    assert len(primary_calls) == 1
    assert len(vertex_calls) == 1
    assert failover.primary_available()


async def test_400_client_error_does_not_fail_over_to_vertex():
    failover = GeminiBackendFailover(cooldown_seconds=3600)
    primary_client, primary_calls = _stream_client(
        lambda _: [_FakeAPIError(400, "INVALID_ARGUMENT")]
    )
    vertex_client, vertex_calls = _stream_client(lambda _: [_chunk("should-not-run")])

    service = GenerationService(
        vertex_client,
        grounding_enabled=False,
        primary_client=primary_client,
        failover=failover,
    )

    text, errors = await _collect_sse_text(service, _chat_request())
    assert text == ""
    assert len(errors) == 1
    assert errors[0]["status_code"] == 400
    assert len(primary_calls) == 1
    assert len(vertex_calls) == 0
    assert failover.primary_available()


async def test_cached_ai_studio_402_inlines_compilation_on_vertex_fallback():
    failover = GeminiBackendFailover(cooldown_seconds=3600)
    primary_client, primary_calls = _stream_client(
        lambda _: [_FakeAPIError(402, "Your prepayment credits are depleted.")]
    )
    vertex_client, vertex_calls = _stream_client(lambda _: [_chunk("vertex-inline-ok")])

    service = GenerationService(
        vertex_client,
        grounding_enabled=True,
        primary_client=primary_client,
        failover=failover,
    )

    req = _chat_request(
        model="gemini-2.5-pro",
        compilation="Important personal memory.",
        cache_name="cachedContents/ai-studio-cache",
    )
    text, errors = await _collect_sse_text(service, req)
    assert text == "vertex-inline-ok"
    assert errors == []
    assert len(primary_calls) == 1
    assert primary_calls[0]["config"].cached_content == "cachedContents/ai-studio-cache"
    assert len(vertex_calls) == 1
    # Vertex call MUST NOT receive the AI Studio cache_name and MUST inline compilation.
    assert getattr(vertex_calls[0].get("config"), "cached_content", None) is None
    flattened = " ".join(
        getattr(part, "text", "") or ""
        for content in vertex_calls[0]["contents"]
        for part in getattr(content, "parts", [])
    )
    assert "Important personal memory." in flattened


async def test_cache_manager_fails_over_and_routes_lifecycle_by_cache_name():
    failover = GeminiBackendFailover(cooldown_seconds=3600)
    primary_create = AsyncMock(
        side_effect=[
            SimpleNamespace(name="cachedContents/studio-1"),
            _FakeAPIError(402, "Your prepayment credits are depleted."),
        ]
    )
    primary_delete = AsyncMock()
    primary_update = AsyncMock()
    primary_client = SimpleNamespace(
        aio=SimpleNamespace(
            caches=SimpleNamespace(
                create=primary_create,
                delete=primary_delete,
                update=primary_update,
            )
        )
    )

    vertex_create = AsyncMock(
        return_value=SimpleNamespace(name="projects/123/locations/global/cachedContents/vertex-1")
    )
    vertex_delete = AsyncMock()
    vertex_update = AsyncMock()
    vertex_client = SimpleNamespace(
        aio=SimpleNamespace(
            caches=SimpleNamespace(
                create=vertex_create,
                delete=vertex_delete,
                update=vertex_update,
            )
        )
    )

    manager = CacheManager(
        vertex_client,
        "gemini-2.5-pro",
        grounding_enabled=True,
        primary_client=primary_client,
        failover=failover,
    )

    # First creation succeeds on primary AI Studio.
    name1, reason1 = await manager.create_compilation_cache("u1", "a" * MIN_CHARS_FOR_CACHE)
    assert name1 == "cachedContents/studio-1"
    assert reason1 == ""

    # Second creation hits 402 on primary -> transparently falls back to Vertex + sets cooldown.
    name2, reason2 = await manager.create_compilation_cache("u2", "b" * MIN_CHARS_FOR_CACHE)
    assert name2 == "projects/123/locations/global/cachedContents/vertex-1"
    assert reason2 == ""
    assert not failover.primary_available()
    assert primary_create.await_count == 2
    assert vertex_create.await_count == 1

    # Lifecycle operations route to the owning backend by cache name prefix.
    await manager.refresh_ttl("cachedContents/studio-1")
    await manager.refresh_ttl("projects/123/locations/global/cachedContents/vertex-1")
    primary_update.assert_awaited_once()
    vertex_update.assert_awaited_once()

    await manager.invalidate_by_name("cachedContents/studio-1")
    await manager.invalidate_by_name("projects/123/locations/global/cachedContents/vertex-1")
    primary_delete.assert_awaited_once()
    vertex_delete.assert_awaited_once()
