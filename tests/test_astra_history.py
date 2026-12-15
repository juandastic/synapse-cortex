import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from app.schemas.models import ChatCompletionRequest
from app.services import astra_history, openrouter_generation
from app.services.openrouter_generation import OpenRouterGenerationService


def history(n, **kwargs):
    messages = []
    for i in range(n):
        messages.append({"role": "user", "content": f"private question {i}"})
        messages.append({"role": "assistant", "content": f"reply {i} " + "x" * 1050})
    messages[0]["content"] = [
        {"type": "image_url", "image_url": {"url": "https://example.org/signed"}},
        {"type": "text", "text": "Original user message"},
    ]
    messages.append({"role": "user", "content": "Correction: Nube, not Río"})
    req = ChatCompletionRequest(
        **{
            "session_id": "s",
            "user_id": "u",
            "posthog_trace_id": "trace",
            "system_instruction": "Persona and retrieved context",
            "compilation": "Private memory",
            "messages": messages,
            **kwargs,
        }
    )
    req._previous_context = "Previous session"
    return req


@pytest.fixture(autouse=True)
def tokenizer(monkeypatch):
    # Offline budget including the summary header, one token per byte.
    monkeypatch.setattr(
        astra_history.tiktoken,
        "get_encoding",
        lambda _: SimpleNamespace(encode_ordinary=lambda text: text.encode()),
    )


def result(content="Suggested turquoise.", finish="stop"):
    return httpx.Response(
        200,
        json={
            "usage": {
                "prompt_tokens": 2130,
                "completion_tokens": 12,
                "is_byok": True,
                "cost": 0,
                "cost_details": {"upstream_inference_cost": 0.0005},
            },
            "choices": [{"finish_reason": finish, "message": {"content": content}}],
        },
    )


@pytest.fixture
async def upstream(monkeypatch):
    calls = []
    summary = Mock(return_value=result())
    stats = Mock()
    monkeypatch.setattr(astra_history, "capture_generation", stats)
    monkeypatch.setattr(openrouter_generation, "capture_generation", stats)

    async def handle(request):
        body = json.loads(request.content)
        if body["model"] == astra_history.SUMMARY_MODEL:
            return summary(body)
        calls.append(body["messages"])
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"usage":{"cost":0.03}}\n\ndata: [DONE]\n\n'
            ),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    service = OpenRouterGenerationService("secret", client)
    try:
        yield SimpleNamespace(service=service, summary=summary, calls=calls, stats=stats)
    finally:
        await service.close()


async def stream(upstream, req):
    events = [chunk async for chunk in upstream.service.stream_chat_completion(req)]
    assert events[-1] == "data: [DONE]\n\n"
    assert json.loads(events[-2][6:])["usage"]["cost"] == 0.03
    assert "turquoise" not in "".join(events)
    if upstream.service._history:
        await asyncio.gather(*list(upstream.service._history.pending.values()))
    return upstream.calls[-1]


async def test_next_turn_compacts_only_older_assistant_text_and_accounts_separately(upstream):
    first = history(9)
    assert await stream(upstream, first) == upstream.service.build_payload(first)["messages"]
    payload = upstream.summary.call_args.args[0]
    assert list(json.loads(payload["messages"][1]["content"]).values()) == [
        first.messages[i].content for i in (1, 3)
    ]
    assert "signed" not in str(payload) and "Private memory" not in str(payload)
    req = history(10)
    original = upstream.service.build_payload(req)["messages"]
    sent = await stream(upstream, req)
    assert upstream.service.build_payload(req)["messages"] == original
    assert [m for m in sent if m["role"] != "assistant"] == [
        m for m in original if m["role"] != "assistant"
    ]
    assert sent[3]["role"] == "assistant"
    assert sent[3]["content"].endswith("Suggested turquoise.")
    assert sent[4:] == original[5:]
    assert len([m for m in sent if m["role"] == "assistant"]) == 9
    assert "Suggested turquoise." not in str(upstream.summary.call_args)
    events = [call.kwargs for call in upstream.stats.call_args_list]
    assert all(e["session_id"] == "s" for e in events)
    summary = next(e for e in events if e["model"] == astra_history.SUMMARY_MODEL)
    assert summary["properties"]["$ai_total_cost_usd"] == 0.0005
    assert "input_messages" not in summary and "output" not in summary
    response = next(e for e in events if e["properties"].get("history_compacted"))
    assert response["properties"]["history_full_replies"] == 8
    assert response["properties"]["history_summarized_replies"] == 2
    assert response["properties"]["history_saved_tokens_estimate"] > 1800


@pytest.mark.parametrize(
    "overrides",
    [
        {"model": "openai/gpt-6.1-sol"},
        {"user_id": None},
        {"session_id": None},
        {"generation_stage": "final"},
        {"generation_stage": "draft"},
    ],
)
async def test_unrelated_requests_unchanged(upstream, overrides):
    req = history(10, **overrides)
    assert await stream(upstream, req) == upstream.service.build_payload(req)["messages"]
    upstream.summary.assert_not_called()


async def test_threshold_and_rollback(upstream):
    for n in (7, 8, 9):
        req = history(n)
        if n == 9:
            req.messages[1].content = req.messages[3].content = "x" * 1000
        assert await stream(upstream, req) == upstream.service.build_payload(req)["messages"]
    upstream.summary.assert_not_called()
    upstream.service = OpenRouterGenerationService(
        "secret", upstream.service._client, compact_history=False
    )
    req = history(14)
    assert await stream(upstream, req) == upstream.service.build_payload(req)["messages"]
    upstream.summary.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(503),
        httpx.ReadTimeout("slow"),
        result(""),
        result("filtered", "content_filter"),
        httpx.Response(200, json={"choices": []}),
    ],
)
async def test_summary_failure_keeps_original_history_and_recovers(upstream, failure):
    upstream.summary.side_effect = [failure, result(), result()]
    await stream(upstream, history(9))
    req = history(10)
    assert await stream(upstream, req) == upstream.service.build_payload(req)["messages"]
    assert "Suggested turquoise." in str(await stream(upstream, history(11)))


async def test_scope_edits_and_expiration(upstream, monkeypatch):
    await stream(upstream, history(9))
    edited = history(10)
    edited.messages[1].content = "changed"
    for req in (history(10, user_id="another"), history(10, session_id="other"), edited):
        assert await stream(upstream, req) == upstream.service.build_payload(req)["messages"]
    assert "Suggested turquoise." in str(await stream(upstream, history(10)))
    clock = astra_history.time.monotonic() + astra_history.TTL_SECONDS + 1
    monkeypatch.setattr(astra_history, "time", SimpleNamespace(monotonic=lambda: clock))
    req = history(11)
    assert await stream(upstream, req) == upstream.service.build_payload(req)["messages"]


async def test_unfinished_summary_never_blocks_or_duplicates_and_shutdown_cancels():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handle(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    service = OpenRouterGenerationService("secret", client)
    req = history(9)
    for _ in range(2):
        stats = service._history.prepare(req, service.build_payload(req)["messages"])
        assert not stats["history_compacted"]
    await asyncio.wait_for(started.wait(), timeout=2)
    assert len(service._history.pending) == 1
    await service.close()
    assert cancelled.is_set() and not service._history.pending


async def test_missing_newest_summary_reuses_only_a_matching_shorter_prefix(upstream):
    await stream(upstream, history(9))
    upstream.summary.side_effect = httpx.ReadTimeout("slow")
    await stream(upstream, history(10))
    req = history(11)
    original = upstream.service.build_payload(req)["messages"]
    sent = await stream(upstream, req)
    assert sent[3]["content"].endswith("Suggested turquoise.")
    assert sent[4:] == original[5:]
    # The draft and final consultation must see consistent original evidence.
    req.generation_stage = "draft"
    assert await stream(upstream, req) == original


async def test_analytics_failure_does_not_disable_summary(upstream):
    upstream.stats.side_effect = RuntimeError("unavailable")
    await stream(upstream, history(9))
    assert "Suggested turquoise." in str(await stream(upstream, history(10)))


@pytest.mark.parametrize("too_long", [result("partial", "length"), result("x" * 2000)])
async def test_length_retry_is_bounded_and_uses_originals(upstream, too_long):
    upstream.summary.side_effect = [too_long, result("Shorter account."), too_long, too_long]
    await stream(upstream, history(9))
    assert upstream.summary.call_count == 2
    first, retry = [c.args[0]["messages"] for c in upstream.summary.call_args_list]
    assert first[0] != retry[0] and first[1] == retry[1]
    sent = await stream(upstream, history(10))
    assert sent[3]["content"].endswith("Shorter account.")
    assert "partial" not in str(sent)
    assert upstream.summary.call_count == 4
    assert len(upstream.service._history.ready) == 1
    assert (
        sum(
            c.kwargs["properties"].get("history_shorter_retry", False)
            for c in upstream.stats.call_args_list
        )
        == 2
    )
