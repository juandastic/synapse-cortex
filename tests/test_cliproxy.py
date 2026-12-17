import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.models import Message

from app.core.cliproxy import CLIProxy
from app.core.config import HYDRATION_MODEL, Settings
from app.core.graphiti_llm import OpenRouterGraphitiClient
from app.core.posthog import posthog_user_context
from app.schemas.models import ChatCompletionRequest
from app.services import astra_history
from app.services.ingestion import EpisodeSummary
from app.services.openrouter_generation import OPENROUTER_URL, OpenRouterGenerationService

LOCAL_KEY = "a" * 64
LOCAL_URL = "http://100.64.1.2:8317/synapse/v1/chat/completions"


def config(**kwargs):
    return Settings(_env_file=None, neo4j_password="db", synapse_api_secret="service", **kwargs)


def test_opt_in_requires_a_private_host_and_owner():
    assert CLIProxy.configured(config()) is None
    for host, owner in [("100.64.1.2", ""), ("8.8.8.8", "owner"), ("localhost", "owner")]:
        with pytest.raises(ValueError):
            CLIProxy.configured(
                config(cliproxy_host=host, cliproxy_owner=owner, cliproxy_api_key=LOCAL_KEY)
            )


@pytest.fixture
async def routes(request):
    failure = getattr(request, "param", None)
    calls = []

    def reply(request):
        body = json.loads(request.content)
        calls.append((str(request.url), request.headers["authorization"], body))
        if str(request.url) == LOCAL_URL:
            if failure == "offline":
                raise httpx.ConnectError("offline", request=request)
            if failure == "unavailable":
                return httpx.Response(503)
        if body.get("stream"):
            return httpx.Response(
                200,
                text=(
                    'data: {"choices":[{"delta":{"content":"OK","reasoning":"private"}}]}\n\n'
                    'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":7}}\n\n'
                    "data: [DONE]\n\n"
                ),
            )
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "id": "test",
                "created": 1,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"summary": "ok"})
                            if "response_format" in body
                            else "summary",
                        },
                    }
                ],
            },
        )

    transport = httpx.MockTransport(reply)
    proxy = CLIProxy(
        config(
            cliproxy_host="100.64.1.2",
            cliproxy_owner="owner",
            cliproxy_api_key=LOCAL_KEY,
            cliproxy_background=True,
        ),
        transport=transport,
    )
    chat = OpenRouterGenerationService(
        "router", httpx.AsyncClient(transport=transport), proxy=proxy
    )
    graph = OpenRouterGraphitiClient(
        LLMConfig(model=HYDRATION_MODEL),
        proxy=proxy,
        client=openai.AsyncOpenAI(
            api_key="router",
            base_url="https://openrouter.ai/api/v1",
            http_client=httpx.AsyncClient(transport=transport),
        ),
    )
    try:
        yield proxy, chat, graph, calls
    finally:
        await chat.close()
        await graph.close()
        await proxy.close()


@pytest.mark.parametrize(
    ("owner", "model", "personal"),
    [
        ("owner", "openai/gpt-6.3-astra", True),
        ("owner", "openai/gpt-6.1-sol", True),
        ("other", "openai/gpt-6.3-astra", False),
        (None, "openai/gpt-6.3-astra", False),
        ("owner", "qwen/qwen3.8-27b", False),
    ],
)
async def test_only_owners_openai_chat_uses_proxy(routes, owner, model, personal):
    _, chat, _, calls = routes
    req = ChatCompletionRequest(
        user_id=owner,
        model=model,
        compilation="memory" * 300,
        messages=[{"role": "user", "content": "question"}],
    )
    req._previous_context = "earlier "
    stream = "".join([event async for event in chat.stream_chat_completion(req)])
    assert "OK" in stream and "[DONE]" in stream and "private" not in stream
    assert model in stream and '"total_tokens": 7' in stream
    ((url, auth, body),) = calls
    assert body["messages"][-1]["content"] == "earlier question"
    if personal:
        assert url == LOCAL_URL and auth == "Bearer " + LOCAL_KEY
        assert body["messages"][0]["content"] == "memory" * 300
        assert body["model"] == model.split("/")[1]
        assert body["reasoning_effort"] == ("medium" if "astra" in model else "high")
        assert {
            "provider",
            "plugins",
            "max_tokens",
            "prompt_cache_options",
            "reasoning",
        }.isdisjoint(body)
    else:
        assert url == OPENROUTER_URL and auth == "Bearer router"
        assert body["model"] == model and "provider" in body


async def test_signed_pdf_is_sent_as_url_only_in_proxy_payload(routes):
    _, chat, _, _ = routes
    url = "https://test.r2.cloudflarestorage.com/doc.pdf?signature=private"
    req = ChatCompletionRequest(
        user_id="owner",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "file", "file": {"file_data": url}},
                    {"type": "image_url", "image_url": {"url": "https://example.org/a"}},
                ],
            }
        ],
    )
    parts = chat._proxy_payload(chat.build_payload(req))["messages"][0]["content"]
    assert parts[0]["file"] == {"file_url": url}
    assert parts[1]["type"] == "image_url"
    assert req.messages[0].content[0].file.file_data == url


@pytest.mark.parametrize("failure", ["quota", "interrupted"])
async def test_proxy_error_never_falls_back_or_exposes_content(routes, failure):
    proxy, chat, _, calls = routes

    def fail(request):
        if failure == "quota":
            return httpx.Response(429, text="secret")
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail), base_url=LOCAL_URL) as client:
        original = proxy.http
        proxy.http = client
        req = ChatCompletionRequest(
            user_id="owner", messages=[{"role": "user", "content": "hello"}]
        )
        stream = "".join([e async for e in chat.stream_chat_completion(req)])
        proxy.http = original
    assert "error" in stream and "[DONE]" not in stream and not calls
    assert "secret" not in stream


@pytest.mark.parametrize("allowed", [True, False])
async def test_memory_routes_by_task_owner_and_consent(routes, allowed):
    proxy, _, graph, calls = routes
    proxy.background = allowed

    async def generate(owner):
        with posthog_user_context(owner):
            await asyncio.sleep(0)
            return await graph.generate_response(
                [Message(role="user", content=owner)], response_model=EpisodeSummary
            )

    assert await asyncio.gather(generate("owner"), generate("other")) == [{"summary": "ok"}] * 2
    assert len(calls) == 2
    for url, auth, body in calls:
        personal = allowed and body["messages"][-1]["content"] == "owner"
        assert url == (LOCAL_URL if personal else OPENROUTER_URL)
        assert auth == "Bearer " + (LOCAL_KEY if personal else "router")
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["model"] == ("gpt-6-luna" if personal else HYDRATION_MODEL)
        assert ("max_completion_tokens" in body) != personal
    if allowed:
        with posthog_user_context("owner"), pytest.raises(ValueError, match="Graph owner"):
            await graph.generate_response([Message(role="user", content="test")], group_id="other")


@pytest.mark.parametrize(
    ("allowed", "owner", "personal"),
    [(True, "owner", True), (False, "owner", False), (True, "other", False)],
)
async def test_summaries_respect_background_consent(routes, monkeypatch, allowed, owner, personal):
    proxy, chat, _, calls = routes
    proxy.background = allowed
    monkeypatch.setattr(
        astra_history.tiktoken,
        "get_encoding",
        lambda _: SimpleNamespace(encode_ordinary=str.encode),
    )
    request = ChatCompletionRequest(
        user_id=owner,
        session_id="s",
        messages=[{"role": "assistant", "content": "x" * 2500} for _ in range(8)],
    )
    chat._history.prepare(request, chat.build_payload(request)["messages"])
    await asyncio.gather(*chat._history.pending.values())
    assert chat._history.ready
    ((url, auth, body),) = calls
    assert url == (LOCAL_URL if personal else OPENROUTER_URL)
    assert auth == "Bearer " + (LOCAL_KEY if personal else "router")
    assert body["model"] == ("gpt-6-luna" if personal else HYDRATION_MODEL)


@pytest.mark.parametrize("routes", ["offline", "unavailable"], indirect=True)
async def test_outage_falls_back_for_chat_summary_and_memory(routes):
    _, chat, graph, calls = routes
    url = "https://test.r2.cloudflarestorage.com/file.pdf?signature=private"
    req = ChatCompletionRequest(
        user_id="owner",
        messages=[{"role": "user", "content": [{"type": "file", "file": {"file_data": url}}]}],
    )
    stream = "".join([e async for e in chat.stream_chat_completion(req)])
    assert "OK" in stream and "[DONE]" in stream
    assert calls[1][2]["messages"][0]["content"][0]["file"]["file_data"] == url
    assert calls[1][2]["plugins"][0]["pdf"]["engine"] == "native"
    with posthog_user_context("owner"):
        assert await graph.generate_response(
            [Message(role="user", content="hello")], response_model=EpisodeSummary
        ) == {"summary": "ok"}
    summary, _ = await chat._history._summarize(
        ("owner", "session", b"test"),
        ["hello"],
        "trace",
        SimpleNamespace(encode_ordinary=str.encode),
    )
    assert "summary" in summary
    assert [(url, auth) for url, auth, body in calls] == [
        (LOCAL_URL, "Bearer " + LOCAL_KEY),
        (OPENROUTER_URL, "Bearer router"),
    ] * 3
