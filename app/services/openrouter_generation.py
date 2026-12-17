"""Chat Completions generation after the shared Cortex memory retrieval step."""

import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
from fastapi import HTTPException
from opentelemetry import trace

from app.core.cliproxy import CLIProxy, fallback_on_outage
from app.core.openrouter_usage import openrouter_usage_properties
from app.core.posthog import capture_generation
from app.schemas.models import ChatCompletionRequest
from app.services.astra_history import ASTRA, AstraHistory
from app.services.prompt_context import split_system_context

logger = logging.getLogger(__name__)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Explicit choices mirrored by the web/Convex chat catalog. No automatic model routing.
MODEL_CONFIG = {
    ASTRA: {"reasoning": {"effort": "medium"}, "images": True, "pdf": True},
    "openai/gpt-6.1-sol": {"reasoning": {"effort": "high"}, "images": True, "pdf": True},
    "anthropic/claude-sonnet-5.5": {
        "reasoning": {"enabled": True, "effort": "high"},
        "images": True,
        "pdf": True,
    },
    "qwen/qwen3.8-max-0902": {"reasoning": {"effort": "high"}, "images": True},
    "qwen/qwen3.8-27b": {
        "reasoning": {"effort": "high"},
        "images": True,
        # Keep the local-model evaluation on one known precision and provider.
        "provider": {"order": ["deepinfra/bf16"], "allow_fallbacks": False},
    },
    "moonshotai/kimi-k2.6": {"reasoning": {"enabled": True}, "images": True},
}


class OpenRouterGenerationService:
    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient | None = None,
        *,
        compact_history: bool = True,
        explicit_cache: bool = True,
        proxy: CLIProxy | None = None,
    ):
        self._proxy = proxy
        self._api_key = api_key
        self._explicit_cache = explicit_cache
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(300, connect=15),
        )

        self._history = (
            AstraHistory(self._client, OPENROUTER_URL, api_key, proxy=proxy)
            if compact_history
            else None
        )

    async def close(self):
        if self._history:
            await self._history.close()
        await self._client.aclose()

    def use_proxy(self, request: ChatCompletionRequest) -> bool:
        return bool(self._proxy and self._proxy.matches(request.user_id, request.model))

    def validate_request(self, request: ChatCompletionRequest):
        config = MODEL_CONFIG.get(request.model)
        if config is None:
            raise HTTPException(400, "Unsupported OpenRouter chat model")
        if not self._api_key and not self.use_proxy(request):
            raise HTTPException(503, "OpenRouter chat generation is not configured")
        if request.has_pdf and not config.get("pdf"):
            raise HTTPException(400, "This model does not support native PDF input")
        has_images = any(
            part.type == "image_url"
            for message in request.messages
            if isinstance(message.content, list)
            for part in message.content
        )
        if has_images and not config["images"]:
            raise HTTPException(
                400,
                "This model does not support images in the conversation. Choose a model with vision.",
            )

    def build_payload(self, request: ChatCompletionRequest) -> dict:
        self.validate_request(request)
        # Memory compilation is always sent as text; Gemini cache IDs never leave Cortex.
        system_parts = [request.system_instruction or ""]
        system_parts.extend(
            message.content
            for message in request.messages
            if message.role == "system" and isinstance(message.content, str)
        )
        messages = []
        prefix, suffix = split_system_context(
            "\n\n".join(part for part in system_parts if part), request.compilation
        )
        cache_options = {}
        # Skip tiny prompts without tokenizing the large compilation on the event loop.
        if (
            self._explicit_cache
            and not self.use_proxy(request)
            and request.model == ASTRA
            and request.user_id
            and len(prefix) >= 1024
        ):
            # Scope routing to this owner and this exact version of persona + memory.
            key = hashlib.sha256(
                json.dumps([request.user_id, prefix], ensure_ascii=False).encode()
            ).hexdigest()
            cache_options = {
                "prompt_cache_key": key,
                "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
            }
            blocks = [
                {"type": "text", "text": prefix, "prompt_cache_breakpoint": {"mode": "explicit"}}
            ]
            if suffix:
                blocks.append({"type": "text", "text": suffix})
            messages.append({"role": "system", "content": blocks})
        elif prefix or suffix:
            messages.append({"role": "system", "content": prefix + suffix})
        previous = request._previous_context
        for message in request.messages:
            if message.role == "system":
                continue
            item = message.model_dump(exclude_none=True)
            if previous and message.role == "user":
                if isinstance(item["content"], str):
                    item["content"] = previous + item["content"]
                else:
                    item["content"].insert(0, {"type": "text", "text": previous})
                previous = ""
            messages.append(item)
        return {
            "model": request.model,
            **cache_options,
            # Never send a document through a third-party OCR fallback.
            **(
                {"plugins": [{"id": "file-parser", "pdf": {"engine": "native"}}]}
                if request.has_pdf
                else {}
            ),
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning": {**MODEL_CONFIG[request.model]["reasoning"], "exclude": True},
            "provider": {
                "require_parameters": True,
                **MODEL_CONFIG[request.model].get("provider", {}),
            },
            "max_tokens": 16384,
        }

    @staticmethod
    def _proxy_payload(payload):
        # Preserve the original messages for a possible OpenRouter fallback.
        messages = []
        for item in payload["messages"]:
            content = item["content"]
            if isinstance(content, list):
                content = [
                    {"type": "file", "file": {"file_url": part["file"]["file_data"]}}
                    if part["type"] == "file"
                    else part
                    for part in content
                ]
            messages.append({"role": item["role"], "content": content})
        return {
            "model": payload["model"].removeprefix("openai/"),
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "reasoning_effort": payload["reasoning"]["effort"],
        }

    @asynccontextmanager
    async def _open_stream(self, payload, *, use_proxy=False):
        if use_proxy:
            req = self._proxy.http.build_request(
                "POST", "chat/completions", json=self._proxy_payload(payload)
            )
            response = None
            with fallback_on_outage():
                candidate = await self._proxy.http.send(req, stream=True)
                if candidate.is_server_error:
                    await candidate.aclose()
                    candidate.raise_for_status()
                response = candidate
            if response is not None:
                try:
                    yield response, "cliproxy"
                finally:
                    await response.aclose()
                return
            if not self._api_key:
                raise RuntimeError("No fallback configured")
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with self._client.stream(
            "POST", OPENROUTER_URL, headers=headers, json=payload
        ) as response:
            # Retry only a rejected request, never an interrupted or already accepted stream.
            if "prompt_cache_options" not in payload or response.status_code not in (400, 404, 422):
                yield response, "openrouter"
                return
            logger.warning("astra.explicit_cache_rejected status=%s", response.status_code)
        del payload["prompt_cache_options"], payload["prompt_cache_key"]
        system = payload["messages"][0]
        system["content"] = "".join(block["text"] for block in system["content"])
        async with self._client.stream(
            "POST", OPENROUTER_URL, headers=headers, json=payload
        ) as response:
            yield response, "openrouter"

    async def stream_chat_completion(
        self, request: ChatCompletionRequest
    ) -> AsyncGenerator[str, None]:
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        started_at = time.monotonic()
        use_proxy = self.use_proxy(request)
        provider = "cliproxy" if use_proxy else "openrouter"
        model_used = request.model
        usage = {}
        input_messages = []
        history_stats = {}
        answer_parts = []
        finish_reason = None
        response_chars = 0
        received_done = False
        upstream_status = None
        with trace.get_tracer(__name__).start_as_current_span(
            f"chat.{provider}.stream",
            attributes={
                "chat.provider": provider,
                "chat.model": request.model,
                "chat.session_id": request.session_id or "",
            },
        ) as span:
            try:
                payload = self.build_payload(request)
                input_messages = payload["messages"]
                if self._history:
                    try:
                        history_stats = self._history.prepare(request, input_messages)
                    except Exception:
                        logger.warning("astra.history_prepare_failed")
                        payload = self.build_payload(request)
                        input_messages = payload["messages"]
                requested_cache = "prompt_cache_options" in payload
                async with self._open_stream(payload, use_proxy=use_proxy) as (response, provider):
                    use_proxy = provider == "cliproxy"
                    span.set_attribute("chat.provider", provider)
                    upstream_status = response.status_code
                    if requested_cache:
                        history_stats["astra_cache_mode"] = (
                            "explicit" if "prompt_cache_options" in payload else "fallback"
                        )
                    if use_proxy:
                        response.raise_for_status()
                    if response.is_error:
                        # Do not log request headers or prompts, including the API key.
                        body = await response.aread()
                        try:
                            detail = (
                                json.loads(body).get("error", {}).get("message", "Request rejected")
                            )
                        except (ValueError, AttributeError):
                            detail = "Request rejected"
                        raise RuntimeError(
                            f"OpenRouter HTTP {response.status_code}: {str(detail)[:300]}"
                        )
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            received_done = True
                            break
                        chunk = json.loads(data)
                        if chunk.get("error"):
                            raise RuntimeError(
                                f"OpenRouter: {str(chunk['error'].get('message', 'Generation failed'))[:300]}"
                            )
                        if not use_proxy:
                            model_used = chunk.get("model") or model_used
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        content = delta.get("content")
                        if isinstance(content, str) and content:
                            response_chars += len(content)
                            answer_parts.append(content)
                            yield self._chunk(
                                completion_id, created, model_used, {"content": content}
                            )
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                if not received_done or not finish_reason:
                    raise RuntimeError("OpenRouter stream ended before completion")
                if not response_chars:
                    raise RuntimeError(
                        "OpenRouter returned no visible answer. Retry the selected model."
                    )
                normalized_usage = {
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                    "thoughts_tokens": (usage.get("completion_tokens_details") or {}).get(
                        "reasoning_tokens"
                    ),
                    "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    ),
                    "cost": openrouter_usage_properties(usage).get("$ai_total_cost_usd"),
                    "cache_enabled": "prompt_cache_options" in payload,
                    "cache_write_tokens": (usage.get("prompt_tokens_details") or {}).get(
                        "cache_write_tokens"
                    ),
                    "grounding_enabled": False,
                    "grounding_used": False,
                    **request.rag_usage_fields,
                }
                if provider == "cliproxy":
                    logger.info("cliproxy.chat_completed model=%s", model_used)
                span.set_attribute("chat.response_chars", response_chars)
                span.set_attribute("chat.model_used", model_used)
                self._capture_generation(
                    provider,
                    request,
                    model_used,
                    input_messages,
                    answer_parts,
                    usage,
                    started_at,
                    finish_reason,
                    history_stats,
                )
                yield self._chunk(
                    completion_id,
                    created,
                    model_used,
                    {},
                    finish_reason,
                    normalized_usage,
                )
                yield "data: [DONE]\n\n"
            except Exception as exc:  # noqa: BLE001 - Send failures through the already-open SSE response.
                error = RuntimeError("PDF generation failed") if request.has_pdf else exc
                if use_proxy:
                    error = RuntimeError(
                        "ChatGPT usage limit reached"
                        if upstream_status == 429
                        else "Synapse could not complete this request with ChatGPT"
                    )
                span.record_exception(error)
                span.set_status(trace.Status(trace.StatusCode.ERROR))
                logger.warning(
                    "%s generation failed for model=%s status=%s type=%s: %s",
                    provider,
                    request.model,
                    upstream_status,
                    type(exc).__name__,
                    error,
                )
                self._capture_generation(
                    provider,
                    request,
                    model_used,
                    input_messages,
                    answer_parts,
                    usage,
                    started_at,
                    "error",
                    history_stats,
                    error=str(error),
                )
                code = 429 if use_proxy and upstream_status == 429 else 502
                yield f"data: {json.dumps({'error': {'message': str(error), 'code': code}})}\n\n"

    @staticmethod
    def _capture_generation(
        provider,
        request,
        model,
        input_messages,
        answer_parts,
        usage,
        started_at,
        finish_reason,
        history_stats,
        error=None,
    ):
        properties = {
            "$ai_latency": time.monotonic() - started_at,
            **openrouter_usage_properties(usage),
            "requested_model": request.model,
            "finish_reason": finish_reason,
            "consultation_stage": request.generation_stage,
            **request.rag_usage_fields,
            **history_stats,
        }
        try:
            capture_generation(
                request.user_id or "anonymous",
                request.posthog_trace_id,
                session_id=request.session_id,
                model=model,
                provider=provider,
                input_messages=None if request.has_pdf else input_messages,
                output="".join(answer_parts),
                input_tokens=usage.get("prompt_tokens"),
                output_tokens=usage.get("completion_tokens"),
                error=error,
                properties={key: value for key, value in properties.items() if value is not None},
            )
        except Exception:
            # Analytics must never interrupt chat generation.
            logger.warning("Could not capture OpenRouter generation analytics", exc_info=True)

    @staticmethod
    def _chunk(completion_id, created, model, delta, finish_reason=None, usage=None):
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        if usage is not None:
            chunk["usage"] = usage
        return f"data: {json.dumps(chunk)}\n\n"
