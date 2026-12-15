from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import tiktoken

from app.api.routes import chat_completions
from app.schemas.models import ChatCompletionRequest
from app.services.generation import GenerationService
from app.services.graph_rag import GraphRagOutcome, build_search_query
from app.services.hydration import HydrationService
from app.services.openrouter_generation import OpenRouterGenerationService
from app.services.previous_session import render_previous_session, verified_previous_session


def make_request():
    return ChatCompletionRequest(
        user_id="owner",
        session_id="new",
        previous_session={
            "session_id": "prior",
            "exchanges": [
                {
                    "at_ms": 1770000000000,
                    "user": "An older thought",
                    "assistant": "Original response",
                },
                {"at_ms": 1770000010000, "user": "Still unfinished", "assistant": "Already asked?"},
            ],
        },
        system_instruction="Role",
        compilation="Memory",
        messages=[
            {"role": "user", "content": "Today's topic"},
            {"role": "assistant", "content": "New reply"},
            {"role": "user", "content": "What now?"},
        ],
    )


@pytest.fixture
def offline_encoder(monkeypatch):
    # No downloads in unit tests. Exercise the full envelope budget with one token per byte.
    monkeypatch.setattr(
        tiktoken,
        "get_encoding",
        lambda _: SimpleNamespace(encode_ordinary=lambda text: text.encode()),
    )


def test_budget_keeps_only_complete_suffix_including_dates_and_guidance(offline_encoder):
    source = make_request().previous_session
    text = render_previous_session(source)
    assert "2026-02-02" in text
    assert text.index("An older thought") < text.index("Already asked?")
    source.exchanges[0].assistant = "x" * 1700
    text = render_previous_session(source)
    assert "An older thought" not in text and "Still unfinished" in text
    source.exchanges[1].user = "y" * 2100
    assert not render_previous_session(source)


async def test_only_active_messages_reach_retrieval_and_all_turns_reach_astra(
    monkeypatch, offline_encoder
):
    request = make_request()
    assert "unfinished" not in request.model_dump_json() and "unfinished" not in repr(request)
    baseline = build_search_query(request.messages)
    graph = SimpleNamespace(
        driver=SimpleNamespace(
            execute_query=AsyncMock(return_value=([{"allowed": True}], None, None))
        )
    )

    async def rag(req, _graph):
        assert not req._previous_context
        assert "unfinished" not in str(req.messages)
        assert build_search_query(req.messages) == baseline
        return GraphRagOutcome(enabled=False, skip_reason="test")

    monkeypatch.setattr("app.api.routes.maybe_run_graph_rag", rag)
    service = OpenRouterGenerationService("test", client=AsyncMock())

    async def generate(req):
        payload = service.build_payload(req)
        assert payload["messages"][0] == {"role": "system", "content": "Role\n\nMemory"}
        assert len(payload["messages"]) == 4
        content = payload["messages"][1]["content"]
        assert content.count("Already asked?") == 1
        assert content.endswith("Today's topic")
        assert payload["messages"][-1]["content"] == "What now?"
        yield "answer"

    monkeypatch.setattr(service, "stream_chat_completion", generate)
    response = await chat_completions(
        request, "secret", None, service, graph, None, HydrationService(None)
    )
    assert [c async for c in response.body_iterator] == ["answer"]
    assert request.messages[0].content == "Today's topic"
    assert request.previous_session is None


async def test_context_only_once_with_images_and_gemini_cache(offline_encoder):
    request = make_request()
    request._previous_context = render_previous_session(request.previous_session)
    service = GenerationService(None)
    for inline in [True, False]:
        contents = await service._build_contents(request, inline_compilation=inline)
        assert sum("Already asked?" in (part.text or "") for c in contents for part in c.parts) == 1
        assert contents[-1].parts[-1].text == "What now?"
    request.messages[0].content = []
    router = OpenRouterGenerationService("test", client=AsyncMock())
    for _ in range(2):
        parts = router.build_payload(request)["messages"][1]["content"]
        assert len(parts) == 1 and "Already asked?" in parts[0]["text"]
    assert request.messages[0].content == []


async def test_unverified_history_and_driver_errors_are_omitted():
    request = make_request()
    query = AsyncMock(side_effect=RuntimeError("unavailable"))
    graph = SimpleNamespace(driver=SimpleNamespace(execute_query=query))
    assert not await verified_previous_session(request, graph)
    query.assert_awaited_once()
    request.session_id = "prior"
    assert not await verified_previous_session(request, graph)
    query.assert_awaited_once()
