import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import HTTPException

from app.schemas.models import ChatCompletionRequest
from app.services.generation import GenerationService
from app.services.hydration import HydrationService
from app.services.openrouter_generation import MODEL_CONFIG, OpenRouterGenerationService


def request(**overrides):
    return ChatCompletionRequest(
        **{
            "provider": "openrouter",
            "model": "openai/gpt-6.1-sol",
            "system_instruction": "Persona. Recalled memory: likes hiking.",
            "compilation": "Compiled memory: lives in Bogota.",
            "cache_name": "cachedContents/gemini-only",
            "messages": [
                {"role": "user", "content": "Remember my city?"},
                {"role": "assistant", "content": "Bogota."},
                {"role": "user", "content": "And my hobby?"},
            ],
            **overrides,
        }
    )


class OpenRouterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.service = OpenRouterGenerationService("test-secret")

    async def asyncTearDown(self):
        await self.service.close()

    async def test_default_astra_medium_receives_memory_and_explicit_vertex_still_works(self):
        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "Where?"}],
            compilation="Remember Madrid",
            system_instruction="Answer briefly.",
        )
        self.assertEqual(req.provider, "openrouter")
        payload = self.service.build_payload(req)
        self.assertEqual(payload["model"], "openai/gpt-6.3-astra")
        self.assertEqual(payload["reasoning"], {"effort": "medium", "exclude": True})
        self.assertIn("Remember Madrid", payload["messages"][0]["content"])
        self.assertIn("Answer briefly.", payload["messages"][0]["content"])
        self.assertEqual(
            ChatCompletionRequest(messages=[], provider="vertex").model, "gemini-4-neon"
        )

    async def test_preserves_persona_compilation_retrieved_memories_and_history(self):
        payload = self.service.build_payload(request())
        self.assertIn("likes hiking", payload["messages"][0]["content"])
        self.assertIn("lives in Bogota", payload["messages"][0]["content"])
        self.assertEqual(
            [m["role"] for m in payload["messages"]],
            ["system", "user", "assistant", "user"],
        )
        self.assertNotIn("cache_name", payload)
        self.assertNotIn("cachedContents", json.dumps(payload))
        self.assertNotIn("google_search", json.dumps(payload))

    async def test_native_pdf_is_forwarded_without_ocr_and_only_to_supported_models(self):
        url = "https://test.r2.cloudflarestorage.com/bucket/pdf/file.pdf?signature=private"
        parts = [
            {"type": "file", "file": {"file_data": url, "filename": "document.pdf"}},
            {"type": "text", "text": "Sum?"},
        ]
        messages = [{"role": "user", "content": parts}]
        for model in ("openai/gpt-6.3-astra", "openai/gpt-6.1-sol", "anthropic/claude-sonnet-5.5"):
            payload = self.service.build_payload(request(messages=messages, model=model))
            self.assertEqual(payload["messages"][-1]["content"], parts)
            self.assertEqual(payload["plugins"][0]["pdf"]["engine"], "native")
        for model in ("moonshotai/kimi-k2.6", "qwen/qwen3.8-27b"):
            with self.assertRaises(HTTPException):
                self.service.build_payload(request(messages=messages, model=model))
        self.assertNotIn("plugins", self.service.build_payload(request()))

        built = await GenerationService(Mock())._build_parts(
            request(messages=messages).messages[0].content
        )
        self.assertEqual(built[0].file_data.mime_type, "application/pdf")
        self.assertEqual(built[0].file_data.file_uri, url)
        self.assertEqual(built[1].text, "Sum?")

    async def test_signed_url_is_not_sent_to_analytics_or_exposed_in_errors(self):
        url = "https://test.r2.cloudflarestorage.com/bucket/pdf/file.pdf?signature=private"
        messages = [{"role": "user", "content": [{"type": "file", "file": {"file_data": url}}]}]
        analytics = Mock()
        with patch("app.core.posthog._posthog_client", analytics):
            chunks, _ = await self._stream(
                json.dumps({"error": {"message": url}}), 400, messages=messages
            )
        self.assertNotIn(url, "".join(chunks))
        self.assertTrue(analytics.capture.called)
        self.assertNotIn(url, str(analytics.capture.call_args))
        models = SimpleNamespace(_ph_client=True, generate_content_stream=AsyncMock())
        service = GenerationService(SimpleNamespace(models=models))
        req = request(messages=messages, model="gemini-4-neon", provider="vertex")
        contents = await service._build_contents(req, inline_compilation=True)
        await service._stream_gemini(req.model, contents, None)
        self.assertTrue(models.generate_content_stream.await_args.kwargs["posthog_privacy_mode"])

    async def test_active_and_legacy_models_use_requested_reasoning(self):
        high_models = {
            "openai/gpt-6.1-sol",
            "anthropic/claude-sonnet-5.5",
            "qwen/qwen3.8-max-0902",
            "qwen/qwen3.8-27b",
        }
        self.assertEqual(
            set(MODEL_CONFIG), high_models | {"moonshotai/kimi-k2.6", "openai/gpt-6.3-astra"}
        )
        for model in MODEL_CONFIG:
            reasoning = self.service.build_payload(request(model=model))["reasoning"]
            self.assertTrue(reasoning["exclude"])
            if model == "openai/gpt-6.3-astra":
                self.assertEqual(reasoning["effort"], "medium")
            elif model in high_models:
                self.assertEqual(reasoning["effort"], "high")
            else:
                self.assertTrue(reasoning["enabled"])

    async def test_qwen_max_snapshot_uses_high_reasoning_and_preserves_images(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/photo.png"}},
                    {"type": "text", "text": "What do you see?"},
                ],
            }
        ]
        payload = self.service.build_payload(
            request(model="qwen/qwen3.8-max-0902", messages=messages)
        )
        self.assertEqual(payload["reasoning"]["effort"], "high")
        self.assertEqual(payload["messages"][1]["content"], messages[0]["content"])

    async def test_qwen_27b_pins_deepinfra_bf16_and_preserves_images_and_memory(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/photo.png"}},
                    {"type": "text", "text": "What do you see?"},
                ],
            }
        ]
        payload = self.service.build_payload(request(model="qwen/qwen3.8-27b", messages=messages))
        self.assertEqual(payload["model"], "qwen/qwen3.8-27b")
        self.assertEqual(payload["reasoning"], {"effort": "high", "exclude": True})
        self.assertEqual(
            payload["provider"],
            {
                "order": ["deepinfra/bf16"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
        )
        self.assertEqual(payload["messages"][1]["content"], messages[0]["content"])
        self.assertIn("likes hiking", payload["messages"][0]["content"])
        self.assertIn("lives in Bogota", payload["messages"][0]["content"])
        for model in MODEL_CONFIG:
            if model != "qwen/qwen3.8-27b":
                self.assertEqual(
                    self.service.build_payload(request(model=model))["provider"],
                    {"require_parameters": True},
                )

    async def test_images_in_earlier_turn_are_never_silently_dropped(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/image.png"},
                    }
                ],
            },
            {"role": "user", "content": "What was in the image?"},
        ]
        for model in MODEL_CONFIG:
            payload = self.service.build_payload(request(model=model, messages=messages))
            self.assertEqual(payload["messages"][1]["content"], messages[0]["content"])

    async def test_disallows_unknown_models_and_missing_key(self):
        for model in [
            "openrouter/auto",
            "google/gemini-3.1-pro-preview",
            "deepseek/deepseek-v4-pro-0813",
            "qwen/qwen3.7-max",
        ]:
            with self.assertRaises(HTTPException):
                self.service.build_payload(request(model=model))
        self.service._api_key = ""
        with self.assertRaises(HTTPException) as error:
            self.service.build_payload(request())
        self.assertEqual(error.exception.status_code, 503)

    async def _stream(self, events, status=200, **overrides):
        seen = []

        def handle(upstream):
            seen.append(json.loads(upstream.content))
            return httpx.Response(status, text=events)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            service = OpenRouterGenerationService("test-secret", client)
            req = request(
                user_id="user", session_id="session", posthog_trace_id="trace", **overrides
            )
            req.rag_usage_fields = {"rag_enabled": True, "rag_nodes": 2}
            chunks = [chunk async for chunk in service.stream_chat_completion(req)]
        return chunks, seen

    async def test_qwen_27b_provider_failure_surfaces_without_another_model_request(self):
        chunks, seen = await self._stream(
            '{"error":{"message":"DeepInfra unavailable"}}',
            503,
            model="qwen/qwen3.8-27b",
        )
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["model"], "qwen/qwen3.8-27b")
        self.assertFalse(seen[0]["provider"]["allow_fallbacks"])
        self.assertIn("DeepInfra unavailable", chunks[-1])
        self.assertNotIn("[DONE]", chunks[-1])

    async def test_stream_normalizes_usage_and_never_exposes_reasoning(self):
        chunks, seen = await self._stream(
            ": heartbeat\n\n"
            'data: {"model":"openai/gpt-6.1-sol","choices":[{"delta":{"reasoning":"private thoughts","content":"Hiking"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"cost":0.001,"completion_tokens_details":{"reasoning_tokens":12}}}\n\n'
            "data: [DONE]\n\n"
        )
        self.assertEqual(len(seen), 1)
        self.assertNotIn("private thoughts", "".join(chunks))
        self.assertNotIn("test-secret", "".join(chunks))
        final = json.loads(chunks[-2][6:])
        self.assertEqual(final["usage"]["thoughts_tokens"], 12)
        self.assertEqual(final["usage"]["rag_nodes"], 2)
        self.assertEqual(final["usage"]["cost"], 0.001)
        self.assertFalse(final["usage"]["grounding_enabled"])
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

    async def test_truncated_empty_and_provider_error_streams_are_failures(self):
        for events, status in [
            ('data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n', 200),
            (
                'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
                200,
            ),
            ('data: {"error":{"message":"Rate limit"}}\n\n', 200),
            ('{"error":{"message":"Invalid API key"}}', 401),
        ]:
            chunks, seen = await self._stream(events, status)
            self.assertEqual(len(seen), 1)
            self.assertIn('"error"', chunks[-1])
            self.assertNotIn("[DONE]", chunks[-1])

    async def test_byok_chat_reports_provider_cost_to_client_and_posthog(self):
        analytics = Mock()
        events = (
            'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":'
            '{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cost":0,'
            '"is_byok":true,"cost_details":{"upstream_inference_cost":0.01}}}\n\n'
            "data: [DONE]\n\n"
        )
        with patch("app.core.posthog._posthog_client", analytics):
            chunks, _ = await self._stream(events)
        final = json.loads(chunks[-2].removeprefix("data: "))
        self.assertEqual(final["usage"]["cost"], 0.01)
        properties = analytics.capture.call_args.kwargs["properties"]
        self.assertEqual(properties["$ai_total_cost_usd"], 0.01)
        self.assertEqual(properties["openrouter_cost_usd"], 0)
        self.assertTrue(properties["is_byok"])

    async def test_posthog_records_generation_usage_cost_and_trace_in_seconds(self):
        analytics = Mock()
        events = (
            'data: {"model":"openai/gpt-6.1-sol","choices":[{"delta":{"reasoning":"private thoughts","content":"Hi "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"there"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"cost":0.001,"completion_tokens_details":{"reasoning_tokens":12},"prompt_tokens_details":{"cached_tokens":50}}}\n\n'
            "data: [DONE]\n\n"
        )
        with (
            patch("app.core.posthog._posthog_client", analytics),
            patch(
                "app.services.openrouter_generation.time.monotonic",
                side_effect=[100, 102],
            ),
        ):
            chunks, _ = await self._stream(events)
        analytics.capture.assert_called_once()
        event = analytics.capture.call_args.kwargs
        self.assertEqual(event["event"], "$ai_generation")
        self.assertEqual(event["distinct_id"], "user")
        props = event["properties"]
        self.assertEqual(props["$ai_trace_id"], "trace")
        self.assertEqual(props["$ai_session_id"], "session")
        self.assertEqual(props["$ai_provider"], "openrouter")
        self.assertEqual(props["$ai_model"], "openai/gpt-6.1-sol")
        self.assertEqual(props["$ai_input_tokens"], 100)
        self.assertEqual(props["$ai_output_tokens"], 20)
        self.assertEqual(props["$ai_total_tokens"], 120)
        self.assertEqual(props["$ai_reasoning_tokens"], 12)
        self.assertEqual(props["$ai_cache_read_input_tokens"], 50)
        self.assertEqual(props["$ai_total_cost_usd"], 0.001)
        self.assertEqual(props["$ai_latency"], 2)
        self.assertEqual(props["rag_nodes"], 2)
        self.assertEqual(props["finish_reason"], "stop")
        self.assertEqual(
            props["$ai_output_choices"], [{"role": "assistant", "content": "Hi there"}]
        )
        self.assertIn("lives in Bogota", props["$ai_input"][0]["content"])
        self.assertNotIn("$ai_is_error", props)
        self.assertNotIn("private thoughts", json.dumps(event))
        self.assertNotIn("test-secret", json.dumps(event))
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")

    async def test_posthog_records_http_truncation_and_partial_stream_failures_once(
        self,
    ):
        for events, status, output in [
            ('{"error":{"message":"Rate limited"}}', 429, ""),
            ('data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n', 200, "Partial"),
            (
                (
                    'data: {"model":"openai/gpt-6.1-sol","choices":[{"delta":{"content":"Partial"}}],"usage":{"prompt_tokens":10,"completion_tokens":2,"cost":0.005}}\n\n'
                    'data: {"error":{"message":"Provider disconnected"}}\n\n'
                ),
                200,
                "Partial",
            ),
        ]:
            with self.subTest(status=status, events=events):
                analytics = Mock()
                with patch("app.core.posthog._posthog_client", analytics):
                    chunks, _ = await self._stream(events, status)
                analytics.capture.assert_called_once()
                props = analytics.capture.call_args.kwargs["properties"]
                self.assertTrue(props["$ai_is_error"])
                self.assertTrue(props["$ai_error"])
                self.assertEqual(props["finish_reason"], "error")
                self.assertEqual(props["$ai_output_choices"][0]["content"], output)
                self.assertEqual(props["$ai_trace_id"], "trace")
                self.assertEqual(props["$ai_session_id"], "session")
                self.assertIn('"error"', chunks[-1])
                if "Provider disconnected" in events:
                    self.assertEqual(props["$ai_input_tokens"], 10)
                    self.assertEqual(props["$ai_total_cost_usd"], 0.005)
                else:
                    self.assertNotIn("$ai_total_cost_usd", props)

    async def test_posthog_failure_does_not_interrupt_successful_chat(self):
        analytics = Mock()
        analytics.capture.side_effect = RuntimeError("Analytics unavailable")
        with patch("app.core.posthog._posthog_client", analytics):
            chunks, _ = await self._stream(
                'data: {"choices":[{"delta":{"content":"Answer"}}]}\n\n'
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
        analytics.capture.assert_called_once()
        self.assertEqual(chunks[-1], "data: [DONE]\n\n")
        self.assertNotIn('"error"', "".join(chunks))


class DispatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_rag_precedes_openrouter_and_vertex_service_is_not_called(self):
        from app.api.routes import chat_completions
        from app.services.graph_rag import GraphRagOutcome

        calls = []

        class Generator:
            def validate_request(self, req):
                calls.append("validate")

            async def stream_chat_completion(self, req):
                calls.append("openrouter")
                self.assert_request = req
                yield "answer"

        generator = Generator()
        vertex = AsyncMock()

        async def rag(req, graph):
            calls.append("rag")
            req.system_instruction += " Additional retrieved memory."
            return GraphRagOutcome(enabled=False, skip_reason="test")

        req = request()
        with patch("app.api.routes.maybe_run_graph_rag", side_effect=rag):
            response = await chat_completions(
                req, "secret", vertex, generator, object(), object(), HydrationService(None)
            )
            self.assertEqual([chunk async for chunk in response.body_iterator], ["answer"])
        self.assertEqual(calls, ["validate", "rag", "openrouter"])
        self.assertIn("Additional retrieved memory", generator.assert_request.system_instruction)
        self.assertIsNone(req.cache_name)
        vertex.stream_chat_completion.assert_not_called()

    async def test_omitted_provider_keeps_vertex_and_uses_supported_cache(self):
        from app.api.routes import chat_completions
        from app.services.graph_rag import GraphRagOutcome

        for model in (
            "gemini-3.1-pro-preview",
            "gemini-4-argon",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
        ):
            with self.subTest(model=model):
                req = ChatCompletionRequest(
                    model=model,
                    messages=[{"role": "user", "content": "Where do I live?"}],
                    system_instruction="Be helpful.",
                    compilation="The user lives in Bogota.",
                    cache_name="cachedContents/unchanged",
                )

                async def chunks():
                    yield SimpleNamespace(text="gemini answer", usage_metadata=None, candidates=[])

                models = SimpleNamespace(generate_content_stream=AsyncMock(return_value=chunks()))
                vertex = GenerationService(SimpleNamespace(aio=SimpleNamespace(models=models)))
                alternative = AsyncMock()
                cache_manager = AsyncMock()
                with patch(
                    "app.api.routes.maybe_run_graph_rag",
                    return_value=GraphRagOutcome(enabled=False, skip_reason="test"),
                ):
                    response = await chat_completions(
                        req,
                        "secret",
                        vertex,
                        alternative,
                        object(),
                        cache_manager,
                        HydrationService(None),
                    )
                    stream = [chunk async for chunk in response.body_iterator]
                self.assertEqual(stream[-1], "data: [DONE]\n\n")
                self.assertNotIn('"error"', "".join(stream))
                self.assertIn("gemini answer", "".join(stream))
                self.assertEqual(req.provider, "vertex")
                kwargs = models.generate_content_stream.await_args.kwargs
                self.assertEqual(
                    kwargs["model"], "gemini-4-neon" if model == "gemini-4-hydrogen" else model
                )
                config = kwargs["config"]
                if model in ("gemini-4-hydrogen", "gemini-4-neon"):
                    self.assertEqual(config.thinking_config.thinking_level, "HIGH")
                else:
                    self.assertIsNone(config.thinking_config)
                if model in (
                    "gemini-4-argon",
                    "gemini-4-hydrogen",
                    "gemini-4-neon",
                    "gemini-4-carbon",
                ):
                    self.assertIsNone(req.cache_name)
                    self.assertIsNone(config.cached_content)
                    self.assertIsNotNone(config.tools[0].google_search)
                    self.assertEqual(
                        kwargs["contents"][0].parts[0].text,
                        "Be helpful.\n\nThe user lives in Bogota.",
                    )
                    cache_manager.refresh_ttl.assert_not_called()
                    cache_manager.invalidate_by_name.assert_not_called()
                else:
                    self.assertEqual(req.cache_name, "cachedContents/unchanged")
                    self.assertEqual(config.cached_content, "cachedContents/unchanged")
                    self.assertIsNone(config.tools)
                alternative.validate_request.assert_not_called()
                alternative.stream_chat_completion.assert_not_called()
