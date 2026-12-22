from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from opentelemetry.instrumentation.utils import is_http_instrumentation_enabled

from app.schemas.models import ChatCompletionRequest
from app.services.generation import GenerationService

URL = "https://test.r2.cloudflarestorage.com/bucket/test%20file.pdf?signature=private%2Fkey"
PDF = b"%PDF-1.7\nprivate document\n%%EOF"


def pdf_request(**kwargs):
    return ChatCompletionRequest(
        model="gemini-3.1-pro-preview",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "file", "file": {"file_data": URL}},
                    {"type": "text", "text": "Summarize"},
                ],
            }
        ],
        **kwargs,
    )


@pytest.fixture
def r2():
    with patch("aiohttp.ClientSession.get") as get:
        response = get.return_value.__aenter__.return_value
        response.status = 200
        response.content = MagicMock()
        response.content_length = len(PDF)
        response.content.iter_chunked.return_value.__aiter__.return_value = [PDF[:3], PDF[3:]]
        yield get, response


async def test_pdf_sent_inline_once_across_cache_retry_with_private_analytics(r2, caplog):
    get, _ = r2

    async def chunks():
        yield SimpleNamespace(text="summary", usage_metadata=None, candidates=[])

    def download(*args, **kwargs):
        assert not is_http_instrumentation_enabled()
        return get.return_value

    get.side_effect = download
    generate = AsyncMock(side_effect=[RuntimeError("expired cache"), chunks()])
    models = SimpleNamespace(_ph_client=True, generate_content_stream=generate)
    service = GenerationService(SimpleNamespace(models=models))
    request = pdf_request(cache_name="projects/test/cachedContents/old", compilation="Context")
    output = "".join([line async for line in service.stream_chat_completion(request)])

    assert "summary" in output
    get.assert_called_once()
    assert str(get.call_args.args[0]) == URL
    assert get.call_args.kwargs["allow_redirects"] is False
    assert generate.await_count == 2
    for call in generate.await_args_list:
        assert call.kwargs["posthog_privacy_mode"] is True
        document, question = call.kwargs["contents"][-1].parts[-2:]
        assert document.file_data is None
        assert document.inline_data.mime_type == "application/pdf"
        assert document.inline_data.data == PDF
        assert question.text == "Summarize"
        assert URL not in str(call)
    assert "private" not in output + caplog.text


@pytest.mark.parametrize(
    "failure", ["redirect", "forbidden", "invalid", "oversize", "chunked", "timeout"]
)
async def test_pdf_failure_prevents_generation_and_keeps_document_private(r2, caplog, failure):
    get, response = r2
    response.content_length = None
    if failure == "redirect":
        response.status = 302
    elif failure == "forbidden":
        response.status = 403
    elif failure == "invalid":
        response.content.iter_chunked.return_value.__aiter__.return_value = [b"private html"]
    elif failure == "oversize":
        response.content_length = 10 * 1024 * 1024 + 1
    elif failure == "chunked":
        response.content.iter_chunked.return_value.__aiter__.return_value = [PDF] + [
            bytes(65536)
        ] * 160
    elif failure == "timeout":
        get.return_value.__aenter__.side_effect = TimeoutError(URL)

    generate = AsyncMock()
    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content_stream=generate))
    )
    service = GenerationService(client)
    output = "".join([line async for line in service.stream_chat_completion(pdf_request())])
    generate.assert_not_awaited()
    assert "PDF generation failed" in output
    assert "private" not in output + caplog.text
