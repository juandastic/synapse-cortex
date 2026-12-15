import json
from unittest.mock import Mock

import httpx
import pytest

from app.schemas.models import ChatCompletionRequest
from app.services.openrouter_generation import OpenRouterGenerationService
from app.services.prompt_context import RAG_HEADER

MEMORY = "Dato estable. " * 500


def request(clock="12:00", recall="Recuerdo", owner="user-a", persona="Persona", memory=MEMORY):
    req = ChatCompletionRequest(
        system_instruction=f"{persona}\n\nCurrent date and time: {clock}{RAG_HEADER}{recall}",
        compilation=memory,
        user_id=owner,
        session_id="session",
        messages=[{"role": "user", "content": f"Pregunta {clock}"}],
    )
    req._previous_context = "Previous session\n"
    return req


def test_only_stable_context_is_cached_across_turns():
    build = OpenRouterGenerationService("secret", client=Mock()).build_payload
    first = build(request())
    second = build(request("12:01", "Otro recuerdo"))
    assert first["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"}
    assert first["prompt_cache_key"] == second["prompt_cache_key"]
    assert "user-a" not in first["prompt_cache_key"]
    prefix, suffix = second["messages"][0]["content"]
    assert prefix == first["messages"][0]["content"][0]
    assert prefix["text"] == "Persona\n\n" + MEMORY
    assert prefix["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert suffix == {
        "type": "text",
        "text": f"\n\nCurrent date and time: 12:01{RAG_HEADER}Otro recuerdo",
    }
    assert second["messages"][1]["content"] == "Previous session\nPregunta 12:01"
    for req in (request(owner="user-b"), request(persona="Other"), request(memory=MEMORY + "edit")):
        assert build(req)["prompt_cache_key"] != first["prompt_cache_key"]


def test_no_explicit_cache_for_other_models_anonymous_tiny_or_disabled():
    build = OpenRouterGenerationService("secret", client=Mock()).build_payload
    other = request()
    other.model = "openai/gpt-6.1-sol"
    disabled = OpenRouterGenerationService("secret", client=Mock(), explicit_cache=False)
    for payload in (
        build(other),
        build(request(owner=None)),
        build(request(memory="")),
        disabled.build_payload(request()),
    ):
        assert "prompt_cache_options" not in payload and "prompt_cache_key" not in payload
        assert isinstance(payload["messages"][0]["content"], str)


@pytest.mark.parametrize("status", [200, 400, 404, 422, 429, 503])
async def test_rejected_cache_request_retries_only_once_and_preserves_the_context(
    status, monkeypatch
):
    capture = Mock()
    monkeypatch.setattr("app.services.openrouter_generation.capture_generation", capture)
    seen = []

    def handle(req):
        seen.append(json.loads(req.content))
        if len(seen) == 1 and status != 200:
            return httpx.Response(
                status, json={"error": {"message": "Unsupported prompt_cache_options"}}
            )
        return httpx.Response(
            200,
            text=(
                'data: {"choices":[{"delta":{"content":"Hola"},"finish_reason":"stop"}]}\n\n'
                'data: {"choices":[],"usage":{"prompt_tokens":1500,"prompt_tokens_details":{"cached_tokens":1100,"cache_write_tokens":20}}}\n\n'
                "data: [DONE]\n\n"
            ),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        service = OpenRouterGenerationService("secret", client)
        events = [event async for event in service.stream_chat_completion(request())]
    capture.assert_called_once()
    if status in (429, 503):
        assert len(seen) == 1 and "error" in events[-1]
        return
    assert events[-1] == "data: [DONE]\n\n"
    usage = json.loads(events[-2][6:])["usage"]
    assert usage["cache_enabled"] is (status == 200)
    assert usage["cache_write_tokens"] == 20 and usage["cached_tokens"] == 1100
    props = capture.call_args.kwargs["properties"]
    assert props["$ai_cache_creation_input_tokens"] == 20
    assert props["$ai_cache_read_input_tokens"] == 1100
    assert props["astra_cache_mode"] == ("explicit" if status == 200 else "fallback")
    if status == 200:
        assert len(seen) == 1
    else:
        assert len(seen) == 2
        assert "prompt_cache_options" not in seen[1] and "prompt_cache_key" not in seen[1]
        assert seen[1]["messages"][0]["content"] == "".join(
            block["text"] for block in seen[0]["messages"][0]["content"]
        )
        assert seen[1]["messages"][1:] == seen[0]["messages"][1:]
