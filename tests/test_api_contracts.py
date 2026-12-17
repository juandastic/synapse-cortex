from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.api.routes import router
from app.core import security
from app.services.hydration_result import CompilationMetadata, GraphStats, HydrationResult
from app.services.job_store import complete_job, create_job, fail_job, get_job, remove_job


@pytest.fixture
async def api_client(monkeypatch):
    # Mount the production router without production lifespan: no Neo4j, LLM or telemetry startup.
    app = FastAPI()
    app.include_router(router)
    monkeypatch.setattr(
        security, "get_settings", lambda: SimpleNamespace(synapse_api_secret="test-secret")
    )
    app.state.hydration_service = SimpleNamespace(
        build_user_knowledge=AsyncMock(
            return_value=HydrationResult(
                compilation_text="User lives in Bogota",
                metadata=CompilationMetadata(
                    is_partial=True, total_estimated_tokens=12, included_node_ids=["node"]
                ),
                graph_stats=GraphStats(entity_count=1, relationship_count=2),
            )
        )
    )
    app.state.cache_manager = SimpleNamespace(
        create_compilation_cache=AsyncMock(return_value=("cachedContents/test", ""))
    )
    app.state.ingestion_service = SimpleNamespace(accept_session=AsyncMock())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        yield client, app.state


@pytest.fixture
def job_id():
    job_id = f"test-{uuid4()}"
    create_job(job_id, "owner", "session")
    yield job_id
    remove_job(job_id)


async def test_health_is_public_but_memory_routes_require_valid_api_secret(api_client):
    client, services = api_client
    assert (await client.get("/health")).status_code == 200
    for headers, code in [({}, 422), ({"X-API-SECRET": "wrong"}, 401)]:
        response = await client.get("/ingest/status/unknown", headers=headers)
        assert response.status_code == code
    services.hydration_service.build_user_knowledge.assert_not_awaited()


async def test_processing_poll_does_not_compile_memory_or_remove_the_job(api_client, job_id):
    client, services = api_client
    response = await client.get(f"/ingest/status/{job_id}", headers={"X-API-SECRET": "test-secret"})
    assert response.status_code == 200
    assert response.json()["status"] == "processing"
    assert get_job(job_id) is not None
    services.hydration_service.build_user_knowledge.assert_not_awaited()
    services.cache_manager.create_compilation_cache.assert_not_awaited()


async def test_completed_poll_returns_memory_cache_and_metadata_then_removes_job(
    api_client, job_id
):
    client, services = api_client
    complete_job(job_id, model="test-model", nodes_extracted=1, edges_extracted=2)
    response = await client.get(
        f"/ingest/status/{job_id}?version=v2", headers={"X-API-SECRET": "test-secret"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["userKnowledgeCompilation"] == "User lives in Bogota"
    assert body["cacheName"] is None
    services.cache_manager.create_compilation_cache.assert_not_awaited()
    assert body["compilationMetadata"]["included_node_ids"] == ["node"]
    assert body["graphStats"]["relationship_count"] == 2
    assert body["metadata"]["model"] == "test-model"
    services.hydration_service.build_user_knowledge.assert_awaited_once_with("owner", version="v2")
    assert get_job(job_id) is None
    assert (
        await client.get(f"/ingest/status/{job_id}", headers={"X-API-SECRET": "test-secret"})
    ).status_code == 404


async def test_failed_poll_returns_retry_information_and_cleans_job(api_client, job_id):
    client, _ = api_client
    fail_job(job_id, "Provider unavailable", "PROVIDER_ERROR")
    response = await client.get(f"/ingest/status/{job_id}", headers={"X-API-SECRET": "test-secret"})
    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert response.json()["code"] == "PROVIDER_ERROR"
    assert get_job(job_id) is None


async def test_poll_failure_preserves_completed_job_so_client_can_retry(api_client, job_id):
    client, services = api_client
    complete_job(job_id)
    method = services.hydration_service.build_user_knowledge
    method.side_effect = RuntimeError("temporarily unavailable")
    assert (
        await client.get(f"/ingest/status/{job_id}", headers={"X-API-SECRET": "test-secret"})
    ).status_code == 500
    assert get_job(job_id).status == "completed"
    method.side_effect = None
    assert (
        await client.get(f"/ingest/status/{job_id}", headers={"X-API-SECRET": "test-secret"})
    ).status_code == 200
    assert get_job(job_id) is None


async def test_chat_completions_reuses_client_trace_id_and_merges_safe_trace_properties(
    api_client, monkeypatch
):
    from app.api import routes

    client, state = api_client
    state.hydration_service.refresh_chat_compilation = AsyncMock()
    state.graphiti = None
    captured_traces: list[tuple[tuple, dict]] = []
    seen_requests: list = []

    async def fake_stream(request, cache_manager=None):
        seen_requests.append(request)
        yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        yield "data: [DONE]\n\n"

    state.generation_service = SimpleNamespace(stream_chat_completion=fake_stream)
    state.openrouter_generation_service = SimpleNamespace(
        validate_request=lambda _req: None,
        stream_chat_completion=fake_stream,
    )
    state.consultative_generation_service = None
    monkeypatch.setattr(
        routes,
        "maybe_run_graph_rag",
        AsyncMock(return_value=SimpleNamespace(enabled=False, skip_reason="test", result=None)),
    )

    monkeypatch.setattr(
        routes,
        "capture_trace",
        lambda *args, **kwargs: captured_traces.append((args, kwargs)),
    )

    response = await client.post(
        "/v1/chat/completions",
        headers={"X-API-SECRET": "test-secret"},
        json={
            "messages": [{"role": "user", "content": "Hola"}],
            "user_id": "user-123",
            "session_id": "sess-123",
            "trace_id": "  trace-abc-123  ",
            "trace_properties": {
                "message_id": "msg-1",
                "persona_name": "Brújula",
                "$ai_trace_id": "should-be-ignored",
                "nullable_prop": None,
                "nested_prop": {"a": 1},
            },
        },
    )

    assert response.status_code == 200
    assert len(seen_requests) == 1
    assert seen_requests[0].posthog_trace_id == "trace-abc-123"
    assert len(captured_traces) == 1
    args, kwargs = captured_traces[0]
    assert args == ("user-123", "trace-abc-123")
    assert kwargs["session_id"] == "sess-123"
    assert kwargs["properties"]["message_id"] == "msg-1"
    assert kwargs["properties"]["persona_name"] == "Brújula"
    assert "$ai_trace_id" not in kwargs["properties"]
    assert "nullable_prop" not in kwargs["properties"]
    assert "nested_prop" not in kwargs["properties"]


async def test_chat_completions_generates_trace_id_when_omitted_or_blank(api_client, monkeypatch):
    from app.api import routes

    client, state = api_client
    state.hydration_service.refresh_chat_compilation = AsyncMock()
    state.graphiti = None
    seen_requests: list = []

    async def fake_stream(request, cache_manager=None):
        seen_requests.append(request)
        yield "data: [DONE]\n\n"

    state.generation_service = SimpleNamespace(stream_chat_completion=fake_stream)
    state.openrouter_generation_service = SimpleNamespace(
        validate_request=lambda _req: None,
        stream_chat_completion=fake_stream,
    )
    state.consultative_generation_service = None
    monkeypatch.setattr(routes, "capture_trace", lambda *args, **kwargs: None)

    response = await client.post(
        "/v1/chat/completions",
        headers={"X-API-SECRET": "test-secret"},
        json={
            "messages": [{"role": "user", "content": "Hola"}],
            "trace_id": "   ",
        },
    )

    assert response.status_code == 200
    assert len(seen_requests) == 1
    assert seen_requests[0].posthog_trace_id
    assert seen_requests[0].posthog_trace_id.strip() != ""


async def test_memory_search_requires_secret_and_scopes_graph_to_owner(api_client):
    from graphiti_core.driver.driver import GraphProvider

    client, state = api_client
    state.graphiti = SimpleNamespace(
        driver=SimpleNamespace(
            provider=GraphProvider.NEO4J,
            fulltext_syntax="",
            execute_query=AsyncMock(return_value=([], None, None)),
        ),
        search_=AsyncMock(
            return_value=SimpleNamespace(
                edges=[
                    SimpleNamespace(uuid="edge", name="HOBBY", fact="likes hiking", valid_at=None)
                ],
                nodes=[],
            )
        ),
    )
    body = {"userId": "owner", "query": "What is my hobby?"}
    path = "/v1/memory/search"
    assert (await client.post(path, json=body, headers={"X-API-SECRET": "bad"})).status_code == 401
    headers = {"X-API-SECRET": "test-secret"}
    assert (
        await client.post(path, json={**body, "query": " "}, headers=headers)
    ).status_code == 422
    state.graphiti.search_.assert_not_awaited()
    result = await client.post(path, json=body, headers=headers)
    assert result.status_code == 200
    assert "likes hiking" in result.json()["context"]
    assert state.graphiti.search_.await_args.kwargs["group_ids"] == ["owner"]
