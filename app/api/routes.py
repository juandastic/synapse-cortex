"""
API Routes - Endpoint definitions for Synapse Cortex.
"""

import asyncio
import logging
import time
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from notion_client import AsyncClient as NotionAsyncClient
from notion_client.client import ClientOptions
from opentelemetry import trace

from app.api.audio import router as audio_router
from app.api.dependencies import (
    ApiKeyDep,
    CacheManagerDep,
    ConsultativeGenerationServiceDep,
    GenerationServiceDep,
    GraphitiDep,
    GraphServiceDep,
    HydrationServiceDep,
    IngestionServiceDep,
    NotionCorrectionServiceDep,
    NotionExportServiceDep,
    OpenRouterGenerationServiceDep,
)
from app.core.observability import (
    anonymize_id,
    classify_error,
    mark_span_error,
    mark_span_success,
    set_span_attributes,
)
from app.core.posthog import capture_trace, new_trace_id
from app.schemas.models import (
    ChatCompletionRequest,
    ChatMessage,
    CompilationMetadataResponse,
    GraphCorrectionRequest,
    GraphCorrectionResponse,
    GraphResponse,
    GraphStatsResponse,
    HealthResponse,
    HydrateRequest,
    HydrateResponse,
    IngestAcceptedResponse,
    IngestRequest,
    IngestStatusResponse,
    MemorySearchRequest,
    NotionCorrectionAcceptedResponse,
    NotionCorrectionProgress,
    NotionCorrectionRequest,
    NotionCorrectionResult,
    NotionCorrectionStatusResponse,
    NotionExportAcceptedResponse,
    NotionExportProgress,
    NotionExportRequest,
    NotionExportResult,
    NotionExportStatusResponse,
)
from app.services.cache_manager import IMPLICIT_CACHE_ONLY_MODELS
from app.services.graph_rag import (
    maybe_run_graph_rag,
    rag_outcome_to_span_attrs,
    rag_outcome_to_usage_fields,
    retrieve_graph_rag_context,
)
from app.services.hydration_result import CompilationMetadata, GraphStats, HydrationResult
from app.services.job_store import get_job, remove_job
from app.services.notion_correction_job_store import (
    create_notion_correction_job,
    get_notion_correction_job,
    remove_notion_correction_job,
)
from app.services.notion_export import resolve_notion_page_id
from app.services.notion_export_job_store import (
    create_notion_export_job,
    get_notion_export_job,
    remove_notion_export_job,
)
from app.services.previous_session import verified_previous_session

logger = logging.getLogger(__name__)
CACHE_PREPARATION_TIMEOUT_SECONDS = 10


async def _compilation_cache(user, result, manager, hydration, *, create=False):
    persisted = getattr(hydration, "persisted", None)
    revision = getattr(result.metadata, "compilation_revision", None)
    if create and persisted and revision and not result.provider_cache_name:
        cached = await persisted.store.provider_cache(user, revision)
        if cached:
            result.provider_cache_name = cached["name"]
            result.provider_cache_model = cached["model"]
            result.provider_cache_expires_at = cached["expires"] or 0
    if (
        result.provider_cache_name
        and result.provider_cache_expires_at > time.time() + 30
        and result.provider_cache_model == getattr(manager, "model_name", None)
    ):
        return result.provider_cache_name, ""
    if not create:
        return None, "deferred_until_chat"
    name, reason = await manager.create_compilation_cache(user, result.compilation_text)
    if name and persisted and revision:
        try:
            await persisted.store.set_cache(
                user, revision, name, manager.model_name, time.time() + manager.ttl_seconds
            )
        except Exception:
            logger.warning("Could not save provider cache association; text remains available")
    return name, reason


async def _prepare_chat_cache(request, manager, hydration):
    """Only a chat targeting the configured legacy Gemini model needs an explicit cache."""
    if (
        request.provider != "vertex"
        or request.model in IMPLICIT_CACHE_ONLY_MODELS
        or request.model != getattr(manager, "model_name", None)
        or request.cache_name
        or not request.user_id
        or not request.compilation
    ):
        return
    result = HydrationResult(
        request.compilation,
        CompilationMetadata(**request.compilationMetadata.model_dump())
        if request.compilationMetadata
        else None,
    )
    try:
        request.cache_name, _ = await asyncio.wait_for(
            _compilation_cache(request.user_id, result, manager, hydration, create=True),
            timeout=CACHE_PREPARATION_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.warning("Chat cache preparation unavailable; sending memory inline")


router = APIRouter()
router.include_router(audio_router)


def _to_metadata_response(
    meta: CompilationMetadata | None,
) -> CompilationMetadataResponse | None:
    if meta is None:
        return None
    return CompilationMetadataResponse(
        is_partial=meta.is_partial,
        total_estimated_tokens=meta.total_estimated_tokens,
        included_node_ids=meta.included_node_ids,
        included_edge_ids=meta.included_edge_ids,
        included_episode_ids=meta.included_episode_ids,
        compilation_revision=meta.compilation_revision,
    )


def _to_graph_stats_response(
    stats: GraphStats | None,
) -> GraphStatsResponse | None:
    if stats is None:
        return None
    return GraphStatsResponse(
        entity_count=stats.entity_count,
        relationship_count=stats.relationship_count,
        total_chars=stats.total_chars,
    )


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Health check endpoint for load balancers and monitoring.

    No authentication required.
    """
    return HealthResponse()


@router.post(
    "/ingest",
    response_model=IngestAcceptedResponse,
    status_code=202,
    tags=["Ingest"],
)
async def ingest_session(
    request: IngestRequest,
    _api_key: ApiKeyDep,
    ingestion_service: IngestionServiceDep,
) -> IngestAcceptedResponse:
    """
    Accept a chat session for async processing (fire-and-forget).

    Returns 202 immediately with jobId and status. Poll GET /ingest/status/{jobId}
    to check completion. If messages are insufficient, returns "skipped" with
    compilation immediately.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    set_span_attributes(
        span,
        {
            "ingest.job_id": request.jobId,
            "ingest.user_id": request.userId,
            "ingest.session_id": request.sessionId,
            "ingest.message_count": len(request.messages),
            "ingest.total_chars": sum(len(m.content) for m in request.messages),
        },
    )
    start = time.monotonic()
    try:
        response = await ingestion_service.accept_session(request)
        set_span_attributes(
            span,
            {
                "ingest.status": response.status,
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        mark_span_success(span, status="skipped" if response.status == "skipped" else "success")
        return response
    except Exception as e:
        category, code = classify_error(e)
        mark_span_error(span, e, category=category, code=code)
        raise


@router.get(
    "/ingest/status/{job_id}",
    response_model=IngestStatusResponse,
    tags=["Ingest"],
)
async def ingest_status(
    job_id: str,
    _api_key: ApiKeyDep,
    hydration_service: HydrationServiceDep,
    cache_manager: CacheManagerDep,
    version: Literal["v1", "v2"] = Query("v1"),
) -> IngestStatusResponse:
    """
    Poll for ingest job status. Returns full result when completed.

    When status is "completed", hydrates compilation from Neo4j on-demand and
    removes the job from memory. When "failed", returns error details and
    removes the job. Returns 404 if job not found.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(span, {"ingest.job_id": job_id})
    job = get_job(job_id)
    if job is None:
        mark_span_error(
            span,
            HTTPException(status_code=404, detail="Job not found"),
            category="validation",
            code="INGEST_JOB_NOT_FOUND",
            extra_attributes={"duration_ms": round((time.monotonic() - start) * 1000, 2)},
        )
        raise HTTPException(status_code=404, detail="Job not found")
    set_span_attributes(
        span,
        {
            "ingest.user_id": job.user_id,
            "ingest.session_id": job.session_id,
            "ingest.status": job.status,
        },
    )

    if job.status == "processing":
        set_span_attributes(span, {"duration_ms": round((time.monotonic() - start) * 1000, 2)})
        mark_span_success(span)
        return IngestStatusResponse(jobId=job_id, status="processing")

    if job.status == "completed":
        try:
            result = await hydration_service.build_user_knowledge(job.user_id, version=version)
        except Exception as e:
            category, code = classify_error(e)
            mark_span_error(span, e, category=category, code=code)
            raise
        ingest_metadata = None
        if (
            job.model is not None
            or job.processing_time_ms is not None
            or job.nodes_extracted is not None
            or job.edges_extracted is not None
            or job.episode_id is not None
        ):
            from app.schemas.models import IngestResponseMetadata

            ingest_metadata = IngestResponseMetadata(
                model=job.model or "unknown",
                processing_time_ms=job.processing_time_ms,
                nodes_extracted=job.nodes_extracted,
                edges_extracted=job.edges_extracted,
                episode_id=job.episode_id,
            )
            set_span_attributes(
                span,
                {
                    "ingest.metadata.model": ingest_metadata.model,
                    "ingest.metadata.processing_time_ms": ingest_metadata.processing_time_ms,
                    "ingest.metadata.nodes_extracted": ingest_metadata.nodes_extracted,
                    "ingest.metadata.edges_extracted": ingest_metadata.edges_extracted,
                    "ingest.metadata.episode_id": ingest_metadata.episode_id,
                },
            )
        # Create Gemini cache for this compilation (skipped for small ones).
        cache_start = time.monotonic()
        cache_name, cache_skip_reason = await _compilation_cache(
            job.user_id,
            result,
            cache_manager,
            hydration_service,
        )
        cache_creation_ms = round((time.monotonic() - cache_start) * 1000, 2)
        set_span_attributes(
            span,
            {
                "cache.created": cache_name is not None,
                "cache.name": cache_name or "",
                "cache.skip_reason": cache_skip_reason,
                "cache.creation_duration_ms": cache_creation_ms,
                "cache.compilation_size_chars": len(result.compilation_text),
            },
        )
        span.add_event(
            "cache_created" if cache_name else "cache_skipped",
            {
                "size_chars": len(result.compilation_text),
                "skip_reason": cache_skip_reason,
            },
        )

        remove_job(job_id)
        set_span_attributes(
            span,
            {
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
                "ingest.compilation_size_chars": len(result.compilation_text),
            },
        )
        mark_span_success(span)
        return IngestStatusResponse(
            jobId=job_id,
            status="completed",
            userKnowledgeCompilation=result.compilation_text,
            compilationMetadata=_to_metadata_response(result.metadata),
            graphStats=_to_graph_stats_response(result.graph_stats),
            metadata=ingest_metadata,
            cacheName=cache_name,
        )

    # job.status == "failed"
    remove_job(job_id)
    set_span_attributes(
        span,
        {
            "duration_ms": round((time.monotonic() - start) * 1000, 2),
            "error.code": job.code or "INGEST_PROCESSING_ERROR",
        },
    )
    mark_span_success(span, status="failed")
    return IngestStatusResponse(
        jobId=job_id,
        status="failed",
        error=job.error,
        code=job.code,
    )


@router.post("/v1/memory/search", tags=["Memory"])
async def search_memory(
    request: MemorySearchRequest, _api_key: ApiKeyDep, graphiti: GraphitiDep
) -> dict[str, str]:
    """Retrieve the same graph and episodic evidence as chat, without generation."""
    try:
        async with asyncio.timeout(25):
            result = await retrieve_graph_rag_context(
                graphiti,
                [ChatMessage(role="user", content=request.query)],
                user_id=request.userId,
                included_edge_ids=set(),
                included_node_ids=set(),
            )
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="Memory search timed out") from exc
    return {"context": result.context_block}


@router.post("/hydrate", response_model=HydrateResponse, tags=["Debug"])
async def hydrate_user(
    request: HydrateRequest,
    _api_key: ApiKeyDep,
    hydration_service: HydrationServiceDep,
    cache_manager: CacheManagerDep,
) -> HydrateResponse:
    """
    Get the current user knowledge compilation without processing new data.

    This is a read-only endpoint useful for:
    - Debugging the current state of a user's knowledge graph
    - Fetching the compilation without re-indexing
    - Testing the hydration logic

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(
        span,
        {
            "hydrate.user_id": anonymize_id(request.userId),
            "hydrate.version": request.version,
        },
    )
    try:
        result = await hydration_service.build_user_knowledge(
            request.userId,
            version=request.version,
        )
        # Create Gemini cache for this compilation (skipped for small ones).
        cache_start = time.monotonic()
        cache_name, cache_skip_reason = await _compilation_cache(
            request.userId,
            result,
            cache_manager,
            hydration_service,
        )
        cache_creation_ms = round((time.monotonic() - cache_start) * 1000, 2)
        set_span_attributes(
            span,
            {
                "hydrate.success": True,
                "hydrate.compilation_size_chars": len(result.compilation_text),
                "hydrate.duration_ms": round((time.monotonic() - start) * 1000, 2),
                "cache.created": cache_name is not None,
                "cache.name": cache_name or "",
                "cache.skip_reason": cache_skip_reason,
                "cache.creation_duration_ms": cache_creation_ms,
                "cache.compilation_size_chars": len(result.compilation_text),
            },
        )
        span.add_event(
            "cache_created" if cache_name else "cache_skipped",
            {
                "size_chars": len(result.compilation_text),
                "skip_reason": cache_skip_reason,
            },
        )
        mark_span_success(span)
        return HydrateResponse(
            success=True,
            userKnowledgeCompilation=result.compilation_text,
            compilationMetadata=_to_metadata_response(result.metadata),
            graphStats=_to_graph_stats_response(result.graph_stats),
            cacheName=cache_name,
        )
    except Exception as e:
        category, code = classify_error(e)
        mark_span_error(
            span,
            e,
            category=category,
            code="HYDRATION_ERROR" if code == "UNEXPECTED_ERROR" else code,
            extra_attributes={
                "hydrate.success": False,
                "hydrate.duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        logger.error(f"Error hydrating user {request.userId}: {e}", exc_info=True)
        return HydrateResponse(
            success=False,
            error=str(e),
            code="HYDRATION_ERROR",
        )


@router.post("/v1/chat/completions", tags=["Chat"])
async def chat_completions(
    request: ChatCompletionRequest,
    _api_key: ApiKeyDep,
    generation_service: GenerationServiceDep,
    openrouter_generation_service: OpenRouterGenerationServiceDep,
    graphiti: GraphitiDep,
    cache_manager: CacheManagerDep,
    hydration_service: HydrationServiceDep,
    consultative_generation_service: ConsultativeGenerationServiceDep = None,
):
    """
    OpenAI-compatible chat completions endpoint with streaming.

    Streams responses using Server-Sent Events (SSE) in the same format
    as OpenAI's API for easy frontend integration.

    When ``user_id`` and ``compilationMetadata`` are present and the graph
    was only partially loaded (``is_partial == True``), a GraphRAG
    retrieval step runs before generation to inject long-tail episodic
    memories into the payload.

    Requires X-API-SECRET header for authentication.
    """
    if request.provider == "openrouter":
        openrouter_generation_service.validate_request(request)
        # This is request-local. The stored Gemini cache stays available for later turns.
        request.cache_name = None
    await hydration_service.refresh_chat_compilation(request)
    await _prepare_chat_cache(request, cache_manager, hydration_service)
    span = trace.get_current_span()
    system_prompt_chars = 0
    has_images = False
    for msg in request.messages:
        if msg.role == "system" and isinstance(msg.content, str):
            system_prompt_chars += len(msg.content)
        if isinstance(msg.content, list):
            has_images = has_images or any(part.type == "image_url" for part in msg.content)

    compilation_attrs: dict[str, object] = {}
    if request.compilationMetadata:
        cm = request.compilationMetadata
        compilation_attrs = {
            "chat.compilation.is_partial": cm.is_partial,
            "chat.compilation.estimated_tokens": cm.total_estimated_tokens,
            "chat.compilation.nodes_count": len(cm.included_node_ids),
            "chat.compilation.edges_count": len(cm.included_edge_ids),
        }

    # --- Gemini cache decision ---
    # Client forwards cache_name from a prior hydration/ingest. When present,
    # generation uses cached_content; otherwise the compilation is inlined.
    # Stale caches trigger a transparent fallback in the generation service.
    cache_skip_reason = "provider_openrouter" if request.provider == "openrouter" else ""
    if request.provider == "vertex" and request.model in IMPLICIT_CACHE_ONLY_MODELS:
        # A client may still forward a cache created before the Gemini upgrade.
        # Keep compilation inline instead of sending an incompatible cache ID.
        request.cache_name = None
        cache_skip_reason = "implicit_cache_only"
    elif request.provider == "vertex" and not request.cache_name:
        if not request.compilation:
            cache_skip_reason = "no_compilation_in_request"
        else:
            cache_skip_reason = "no_cache_name_from_client"

    cache_attrs: dict[str, object] = {
        "cache.enabled": request.cache_name is not None,
        "cache.name": request.cache_name or "",
        "cache.skip_reason": cache_skip_reason,
        "cache.compilation_chars": len(request.compilation or ""),
    }
    span.add_event(
        "cache_decision",
        {
            "enabled": request.cache_name is not None,
            "reason": cache_skip_reason or "using_cache",
        },
    )

    # --- PostHog trace: emit early so RAG span and generation group under it ---
    supplied_trace_id = (request.trace_id or "").strip()
    request.posthog_trace_id = supplied_trace_id or new_trace_id()
    extra_trace_props = {
        key: value
        for key, value in (request.trace_properties or {}).items()
        if not key.startswith("$") and isinstance(value, (str, int, float, bool))
    }
    try:
        capture_trace(
            request.user_id or "anonymous",
            request.posthog_trace_id,
            name="chat_completion",
            session_id=request.session_id,
            properties={
                **extra_trace_props,
                "cache_enabled": request.cache_name is not None,
                "cache_skip_reason": cache_skip_reason,
                "cache_compilation_size_chars": len(request.compilation or ""),
            },
        )
    except Exception:
        logger.warning("chat.trace_capture_failed trace_id=%s", request.posthog_trace_id)

    # --- GraphRAG Context Retrieval ---
    rag_outcome = await maybe_run_graph_rag(request, graphiti)
    request._previous_context = await verified_previous_session(request, graphiti)
    request.previous_session = None
    rag_attrs = rag_outcome_to_span_attrs(rag_outcome)
    rag_attrs["chat.previous_session_chars"] = len(request._previous_context)
    request.rag_usage_fields = rag_outcome_to_usage_fields(rag_outcome)

    set_span_attributes(
        span,
        {
            "chat.model": request.model,
            "chat.provider": request.provider,
            "chat.stream": request.stream,
            "chat.messages_count": len(request.messages),
            "chat.system_prompt_chars": system_prompt_chars,
            "chat.has_images": has_images,
            **compilation_attrs,
            **rag_attrs,
            **cache_attrs,
        },
    )
    mark_span_success(span)
    if consultative_generation_service is not None:
        stream = consultative_generation_service.stream_chat_completion(
            request, cache_manager=cache_manager
        )
    elif request.provider == "openrouter":
        stream = openrouter_generation_service.stream_chat_completion(request)
    else:
        stream = generation_service.stream_chat_completion(request, cache_manager=cache_manager)
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/v1/graph/{group_id}", response_model=GraphResponse, tags=["Graph"])
async def get_graph(
    group_id: str,
    _api_key: ApiKeyDep,
    graph_service: GraphServiceDep,
) -> GraphResponse:
    """
    Retrieve the knowledge graph for a user in react-force-graph format.

    Returns nodes (entities) and links (relationships) suitable for
    rendering with react-force-graph-2d. Each node includes a `val` field
    representing its connection count for automatic visual sizing.

    Only returns currently valid relationships (non-expired) and excludes
    Episodic nodes.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(span, {"graph.group_id": anonymize_id(group_id)})
    try:
        response = await graph_service.get_graph(group_id)
        set_span_attributes(
            span,
            {
                "graph.nodes_count": len(response.nodes),
                "graph.links_count": len(response.links),
                "graph.duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        mark_span_success(span)
        return response
    except Exception as e:
        category, code = classify_error(e)
        mark_span_error(span, e, category=category, code=code)
        raise


@router.post(
    "/v1/graph/correction",
    response_model=GraphCorrectionResponse,
    tags=["Graph"],
)
async def correct_memory(
    request: GraphCorrectionRequest,
    _api_key: ApiKeyDep,
    graph_service: GraphServiceDep,
) -> GraphCorrectionResponse:
    """
    Apply a natural language memory correction via Graphiti.

    Instead of direct CRUD operations on graph nodes (which would break
    embeddings and temporal integrity), this endpoint feeds the correction
    text through Graphiti's add_episode pipeline. Graphiti will automatically
    invalidate outdated edges and create new ones.

    Example correction: "Ya no quiero aplicar a la Visa O-1, decidí quedarme
    en Colombia por ahora."

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(
        span,
        {
            "graph.correction.group_id": anonymize_id(request.group_id),
            "graph.correction.text_length_chars": len(request.correction_text),
        },
    )
    try:
        await graph_service.correct_memory(
            group_id=request.group_id,
            correction_text=request.correction_text,
        )
        set_span_attributes(
            span,
            {
                "graph.correction.success": True,
                "graph.correction.duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        mark_span_success(span)
        return GraphCorrectionResponse(success=True)
    except Exception as e:
        category, code = classify_error(e)
        mark_span_error(
            span,
            e,
            category=category,
            code="MEMORY_CORRECTION_ERROR" if code == "UNEXPECTED_ERROR" else code,
            extra_attributes={
                "graph.correction.success": False,
                "graph.correction.duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        logger.error(
            f"Error correcting memory for group {request.group_id}: {e}",
            exc_info=True,
        )
        return GraphCorrectionResponse(
            success=False,
            error=str(e),
            code="MEMORY_CORRECTION_ERROR",
        )


# =============================================================================
# Notion Export
# =============================================================================


@router.post(
    "/v1/notion/export",
    response_model=NotionExportAcceptedResponse,
    status_code=202,
    tags=["Notion"],
)
async def start_notion_export(
    request: NotionExportRequest,
    _api_key: ApiKeyDep,
    notion_export_service: NotionExportServiceDep,
) -> NotionExportAcceptedResponse:
    """
    Export a user's knowledge graph into Notion databases.

    Validates the Notion token and resolves the parent page synchronously,
    then launches the multi-step pipeline as a background task.
    Poll GET /v1/notion/export/status/{jobId} for progress and results.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(
        span,
        {
            "export.user_id": anonymize_id(request.userId),
            "export.page_name": request.pageName,
            "export.language": request.language,
        },
    )

    # Validate the Notion token and resolve the parent page before accepting
    try:
        notion = NotionAsyncClient(
            options=ClientOptions(
                auth=request.notionToken,
                notion_version="2022-06-28",
            )
        )
        page_id = await resolve_notion_page_id(notion, request.pageName)
    except ValueError as exc:
        mark_span_error(
            span,
            exc,
            category="validation",
            code="NOTION_PAGE_NOT_FOUND",
            extra_attributes={
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        mark_span_error(
            span,
            exc,
            category="upstream",
            code="NOTION_AUTH_ERROR",
            extra_attributes={
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        raise HTTPException(
            status_code=400,
            detail="Failed to connect to Notion. Check your token and page permissions.",
        ) from exc

    job_id = str(uuid.uuid4())
    create_notion_export_job(job_id, user_id=request.userId, page_name=request.pageName)

    notion_export_service.start_export(
        job_id=job_id,
        user_id=request.userId,
        notion_token=request.notionToken,
        page_name=request.pageName,
        page_id=page_id,
        language=request.language,
    )

    set_span_attributes(
        span,
        {
            "export.job_id": job_id,
            "export.page_id": page_id,
            "duration_ms": round((time.monotonic() - start) * 1000, 2),
        },
    )
    mark_span_success(span)
    return NotionExportAcceptedResponse(
        jobId=job_id,
        pageId=page_id,
    )


@router.get(
    "/v1/notion/export/status/{job_id}",
    response_model=NotionExportStatusResponse,
    tags=["Notion"],
)
async def notion_export_status(
    job_id: str,
    _api_key: ApiKeyDep,
) -> NotionExportStatusResponse:
    """
    Poll for Notion export job status.

    Returns progress while processing, full result on completion.
    Terminal states (completed/failed) remove the job from memory.
    Returns 404 if the job is not found.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(span, {"export.job_id": job_id})

    job = get_notion_export_job(job_id)
    if job is None:
        mark_span_error(
            span,
            HTTPException(status_code=404, detail="Export job not found"),
            category="validation",
            code="EXPORT_JOB_NOT_FOUND",
            extra_attributes={
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        raise HTTPException(status_code=404, detail="Export job not found")

    set_span_attributes(
        span,
        {
            "export.user_id": anonymize_id(job.user_id),
            "export.status": job.status,
            "export.current_step": job.current_step,
        },
    )

    if job.status == "processing":
        set_span_attributes(
            span,
            {"duration_ms": round((time.monotonic() - start) * 1000, 2)},
        )
        mark_span_success(span)
        return NotionExportStatusResponse(
            jobId=job_id,
            status="processing",
            progress=NotionExportProgress(
                currentStep=job.current_step,
                categoriesDesigned=job.categories_count,
                entriesExtracted=job.entries_count,
            ),
        )

    if job.status == "completed":
        result = NotionExportResult(
            databaseIds=job.database_ids or {},
            summaryPageUrl=job.summary_page_url,
            categoriesCount=job.categories_count or 0,
            entriesCount=job.entries_count or 0,
            durationMs=job.duration_ms or 0,
        )
        remove_notion_export_job(job_id)
        set_span_attributes(
            span,
            {"duration_ms": round((time.monotonic() - start) * 1000, 2)},
        )
        mark_span_success(span)
        return NotionExportStatusResponse(
            jobId=job_id,
            status="completed",
            result=result,
        )

    # job.status == "failed"
    error = job.error
    code = job.code
    remove_notion_export_job(job_id)
    set_span_attributes(
        span,
        {
            "duration_ms": round((time.monotonic() - start) * 1000, 2),
            "error.code": code or "EXPORT_PROCESSING_ERROR",
        },
    )
    mark_span_success(span, status="failed")
    return NotionExportStatusResponse(
        jobId=job_id,
        status="failed",
        error=error,
        code=code,
    )


# =============================================================================
# Notion Correction Import
# =============================================================================


@router.post(
    "/v1/notion/corrections",
    response_model=NotionCorrectionAcceptedResponse,
    status_code=202,
    tags=["Notion"],
)
async def start_notion_corrections(
    request: NotionCorrectionRequest,
    _api_key: ApiKeyDep,
    notion_correction_service: NotionCorrectionServiceDep,
) -> NotionCorrectionAcceptedResponse:
    """
    Import user corrections from Notion databases back into the knowledge graph.

    Reads rows where "Needs Review" is checked, extracts correction notes,
    and applies them via Graphiti's add_episode with contradiction detection.
    Poll GET /v1/notion/corrections/status/{jobId} for progress and results.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(
        span,
        {
            "correction.user_id": anonymize_id(request.userId),
            "correction.page_name": request.pageName,
        },
    )

    # Validate the Notion token and resolve the parent page
    try:
        notion = NotionAsyncClient(
            options=ClientOptions(
                auth=request.notionToken,
                notion_version="2022-06-28",
            )
        )
        page_id = await resolve_notion_page_id(notion, request.pageName)
    except ValueError as exc:
        mark_span_error(
            span,
            exc,
            category="validation",
            code="NOTION_PAGE_NOT_FOUND",
            extra_attributes={
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        mark_span_error(
            span,
            exc,
            category="upstream",
            code="NOTION_AUTH_ERROR",
            extra_attributes={
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        raise HTTPException(
            status_code=400,
            detail="Failed to connect to Notion. Check your token and page permissions.",
        ) from exc

    job_id = str(uuid.uuid4())
    create_notion_correction_job(job_id, group_id=request.userId)

    notion_correction_service.start_import(
        job_id=job_id,
        group_id=request.userId,
        notion_token=request.notionToken,
        page_id=page_id,
        page_name=request.pageName,
        language=request.language,
    )

    set_span_attributes(
        span,
        {
            "correction.job_id": job_id,
            "correction.page_id": page_id,
            "duration_ms": round((time.monotonic() - start) * 1000, 2),
        },
    )
    mark_span_success(span)
    return NotionCorrectionAcceptedResponse(jobId=job_id, pageId=page_id)


@router.get(
    "/v1/notion/corrections/status/{job_id}",
    response_model=NotionCorrectionStatusResponse,
    tags=["Notion"],
)
async def notion_correction_status(
    job_id: str,
    _api_key: ApiKeyDep,
) -> NotionCorrectionStatusResponse:
    """
    Poll for Notion correction import job status.

    Returns progress while processing, full result on completion.
    Terminal states (completed/failed) remove the job from memory.
    Returns 404 if the job is not found.

    Requires X-API-SECRET header for authentication.
    """
    span = trace.get_current_span()
    start = time.monotonic()
    set_span_attributes(span, {"correction.job_id": job_id})

    job = get_notion_correction_job(job_id)
    if job is None:
        mark_span_error(
            span,
            HTTPException(status_code=404, detail="Correction job not found"),
            category="validation",
            code="CORRECTION_JOB_NOT_FOUND",
            extra_attributes={
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            },
        )
        raise HTTPException(status_code=404, detail="Correction job not found")

    set_span_attributes(
        span,
        {
            "correction.group_id": anonymize_id(job.group_id),
            "correction.status": job.status,
            "correction.current_step": job.current_step,
        },
    )

    if job.status == "processing":
        set_span_attributes(
            span,
            {"duration_ms": round((time.monotonic() - start) * 1000, 2)},
        )
        mark_span_success(span)
        return NotionCorrectionStatusResponse(
            jobId=job_id,
            status="processing",
            progress=NotionCorrectionProgress(
                currentStep=job.current_step,
                databasesScanned=job.databases_scanned,
                correctionsFound=job.corrections_found,
                correctionsApplied=job.corrections_applied,
                correctionsFailed=job.corrections_failed,
            ),
        )

    if job.status == "completed":
        result = NotionCorrectionResult(
            correctionsFound=job.corrections_found or 0,
            correctionsApplied=job.corrections_applied or 0,
            correctionsFailed=job.corrections_failed or 0,
            failedCorrections=job.failed_corrections,
            durationMs=job.duration_ms or 0,
        )
        remove_notion_correction_job(job_id)
        set_span_attributes(
            span,
            {"duration_ms": round((time.monotonic() - start) * 1000, 2)},
        )
        mark_span_success(span)
        return NotionCorrectionStatusResponse(
            jobId=job_id,
            status="completed",
            result=result,
        )

    # job.status == "failed"
    error = job.error
    code = job.code
    remove_notion_correction_job(job_id)
    set_span_attributes(
        span,
        {
            "duration_ms": round((time.monotonic() - start) * 1000, 2),
            "error.code": code or "CORRECTION_PROCESSING_ERROR",
        },
    )
    mark_span_success(span, status="failed")
    return NotionCorrectionStatusResponse(
        jobId=job_id,
        status="failed",
        error=error,
        code=code,
    )
