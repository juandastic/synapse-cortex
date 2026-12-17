"""
Ingestion Service - Processes chat sessions via Graphiti.

Graphiti add_episode extracts entities and relationships into Neo4j.
Published hydration builds after evidence finalization; status reads it or uses the v2 fallback.

Async flow: accept_session returns 202 immediately, _process_background runs in background.
"""

import asyncio
import logging
import math
import time
from datetime import datetime

from graphiti_core import Graphiti
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import EpisodeType
from graphiti_core.prompts.models import Message
from opentelemetry import trace
from pydantic import BaseModel

from app.core.observability import (
    classify_error,
    mark_span_error,
    mark_span_success,
    set_span_attributes,
)
from app.core.posthog import capture_span, capture_trace, new_trace_id, posthog_user_context
from app.schemas.models import (
    IngestAcceptedResponse,
    IngestMessage,
    IngestRequest,
)
from app.services.attachment_evidence import extract_documents
from app.services.continuity import index_episode
from app.services.episode_recall import bounded_user_turns
from app.services.job_store import complete_job, create_job, fail_job, get_job
from app.services.session_synthesis import store_synthesis, synthesize

logger = logging.getLogger(__name__)

# Minimum requirements for ingestion
MIN_MESSAGES = 1
MIN_TOTAL_CHARS = 5

# Stable partition sizes and fallback if synthesis is unavailable.
# User messages carry the signal (personal details, decisions, experiences);
# assistant responses are verbose and add noise to entity extraction.
ASSISTANT_TRUNCATE_LIMIT = 300

# Long multi-topic sessions lose extraction recall when sent as a single large episode.
# Split along turn boundaries once a formatted session exceeds this threshold.
INGEST_CHUNK_CHAR_LIMIT = 6000
MAX_INGEST_CHUNKS = 10
CHUNK_RETRY_ATTEMPTS = 2
CHUNK_RETRY_DELAY_SECONDS = 1.0

EPISODE_EXTRACTION_INSTRUCTIONS = (
    "Treat concrete events the User describes, such as a wedding or a trip, as entities that "
    "can connect the User to the experience. Also treat specific product categories, "
    "ingredients, routines, or practices as entities when the User states a durable "
    "preference, dislike, avoidance, or adverse reaction (for example, hair styling categories, "
    "topical ingredients, foods, or routines), so those constraints are preserved as relations "
    "even when no brand name is given. Preserve what the User said, decided, or felt about "
    "the event, including details that do not name a person or place, when supported by the "
    "episode. Preserve changes in ability, goals, recurring experiences and corrections "
    "with their concrete context. Attribute perceptions, emotions, and uncertainty to the speaker. Do not turn "
    "suggestions or interpretations by Assistant into facts about the User. In fact text, "
    "retain a jointly developed idea only as an attributed working hypothesis when the user "
    "engages with it. Respect later corrections and rejections. Never infer agreement. "
    "For dates, preserve the speaker's temporal wording for past events. Use an exact event date in the "
    "fact only if the user explicitly supplied it. Populate validity timestamps for current "
    "or ongoing facts as prescribed by the graph timestamp rules. Returning no relations is "
    "valid when the episode provides no evidence."
)

SUMMARY_PROMPT = (
    "Summarize this conversation in 2-4 concise sentences in the same language as the "
    "conversation. Focus on: key topics discussed, concrete products or practices mentioned, "
    "durable user preferences, dislikes, or adverse reactions, decisions made, and important "
    "insights. Prioritize the user's own corrections, recurring patterns, what changed, "
    "what is still hard, and the purpose behind decisions. Attribute preferences and reactions to the user rather than assistant "
    "suggestions. Keep proposed explanations explicitly tentative and attributed. Be factual and concise. Return the summary in the requested JSON schema."
)

# Cap input to the summarization call to control cost
SUMMARY_INPUT_LIMIT = 8000
SUMMARY_TIMEOUT_SECONDS = 30
SUMMARY_STORE_TIMEOUT_SECONDS = 10


class EpisodeSummary(BaseModel):
    summary: str


class IngestionService:
    """Service for processing chat sessions into the knowledge graph."""

    def __init__(
        self,
        graphiti: Graphiti,
        model: str,
        hydration_changed=None,
        *,
        synthesis_llm=None,
        vision=None,
        vision_primary=None,
        vision_failover=None,
    ):
        self._ingest_lock = asyncio.Lock()
        self.synthesis_llm = synthesis_llm
        self.vision_primary = vision_primary
        self.vision_failover = vision_failover
        self.vision = vision
        self.graphiti = graphiti
        self.model = model
        self.hydration_changed = hydration_changed

    async def accept_session(self, request: IngestRequest) -> IngestAcceptedResponse:
        """
        Accept an ingest request: validate, create job entry, launch background processing.
        Returns immediately with 202. If messages are insufficient, returns "skipped" —
        the frontend uses its cached knowledge as fallback.
        """
        if not self._should_ingest(request.messages):
            logger.info(
                f"Skipping ingestion for session {request.sessionId}: "
                f"insufficient messages ({len(request.messages)} messages)"
            )
            return IngestAcceptedResponse(
                jobId=request.jobId,
                status="skipped",
            )

        # Idempotency: if job already exists (duplicate submit), return current status
        if not create_job(request.jobId, request.userId, request.sessionId):
            job = get_job(request.jobId)
            assert job is not None  # create_job returned False so it exists
            return IngestAcceptedResponse(
                jobId=request.jobId,
                status="processing",
            )

        # Launch background processing
        asyncio.create_task(self._process_background(request.jobId, request))

        return IngestAcceptedResponse(
            jobId=request.jobId,
            status="processing",
        )

    async def _process_background(self, job_id: str, request: IngestRequest) -> None:
        # The single worker shares RAM with Neo4j. Queue extraction outside HTTP
        # handlers so accepting and polling jobs and serving chat remain independent.
        async with self._ingest_lock:
            await self._ingest(job_id, request)

    async def _ingest(self, job_id: str, request: IngestRequest) -> None:
        """
        Background task: run Graphiti add_episode, update job store on completion/failure.
        Queues hydration only after finalizing evidence; never waits for compilation.
        """
        tracer = trace.get_tracer(__name__)
        posthog_trace_id = new_trace_id()
        with tracer.start_as_current_span(
            "ingest.process_background",
            attributes={
                "ingest.job_id": job_id,
                "ingest.user_id": request.userId,
                "ingest.session_id": request.sessionId,
            },
        ) as span:
            start = time.monotonic()
            message_chunks = self._chunk_messages(request.messages)
            episode_content = ""
            parts = []
            total_chunks = len(message_chunks)
            committed_chunks = 0
            skipped_chunks = 0
            recovered_chunks = 0
            failed_chunks = 0
            last_error: Exception | None = None
            total_nodes = 0
            total_edges = 0
            last_episode_id: str | None = None
            end_timestamp_seconds = request.metadata.sessionEndedAt / 1000
            try:
                start_time = time.monotonic()
                with posthog_user_context(request.userId, posthog_trace_id, request.sessionId):
                    synthesis = await synthesize(self.synthesis_llm, request.messages)
                summaries = (
                    {c.turn: c.summary for c in synthesis.contributions} if synthesis else None
                )
                offset = 0
                for idx, chunk_messages in enumerate(message_chunks):
                    chunk_content = self._format_messages_for_graphiti(
                        chunk_messages, summaries, offset
                    )
                    offset += len(chunk_messages)
                    if len(episode_content) < 2000:
                        episode_content += chunk_content[:2000] + "\n\n"
                    episode_name = (
                        f"session_{request.sessionId}"
                        if total_chunks == 1
                        else f"session_{request.sessionId}_part_{idx + 1}"
                    )
                    existing = await self._existing_episode(request.userId, episode_name)
                    if existing is not None:
                        existing_uuid = existing["uuid"]
                        if existing.get("content") is not None:
                            await self._finalize_episode_evidence(
                                episode_uuid=existing_uuid,
                                user_id=request.userId,
                                session_id=request.sessionId,
                                posthog_trace_id=posthog_trace_id,
                                episode_content=existing["content"],
                                messages=chunk_messages,
                                # A later expiry must never become an original historical edge.
                                closed_edges=None,
                                existing=existing,
                            )
                            recovered_chunks += 1
                        logger.info(
                            f"Skipping already-ingested episode {episode_name} "
                            f"({existing_uuid}) for user {request.userId}"
                        )
                        parts.append(existing_uuid)
                        skipped_chunks += 1
                        last_episode_id = existing_uuid
                        continue

                    chunk_reference_time = datetime.fromtimestamp(
                        end_timestamp_seconds - (total_chunks - 1 - idx)
                    )
                    logger.info(f"Adding episode {episode_name} for user {request.userId}")

                    result = None
                    chunk_error: Exception | None = None
                    for attempt in range(CHUNK_RETRY_ATTEMPTS):
                        try:
                            with posthog_user_context(
                                request.userId, posthog_trace_id, request.sessionId
                            ):
                                result = await self.graphiti.add_episode(
                                    name=episode_name,
                                    episode_body=chunk_content,
                                    source=EpisodeType.message,
                                    source_description=(
                                        "User memory saved via Synapse MCP"
                                        if request.sessionId.startswith("mcp_")
                                        else "Chat conversation from Synapse AI Chat application"
                                    ),
                                    group_id=request.userId,
                                    custom_extraction_instructions=EPISODE_EXTRACTION_INSTRUCTIONS,
                                    reference_time=chunk_reference_time,
                                )
                            chunk_error = None
                            break
                        except Exception as exc:
                            chunk_error = exc
                            if attempt + 1 < CHUNK_RETRY_ATTEMPTS:
                                logger.warning(
                                    f"Episode {episode_name} attempt {attempt + 1} failed, "
                                    f"retrying: {exc}"
                                )
                                await asyncio.sleep(CHUNK_RETRY_DELAY_SECONDS)

                    if chunk_error is not None or result is None:
                        failed_chunks += 1
                        last_error = chunk_error or RuntimeError(
                            f"Episode {episode_name} returned no result"
                        )
                        logger.error(
                            f"Failed episode chunk {episode_name} for user {request.userId}: "
                            f"{last_error}",
                            exc_info=last_error,
                        )
                        continue

                    committed_chunks += 1
                    total_nodes += len(result.nodes)
                    total_edges += len(result.edges)
                    if result.episode:
                        last_episode_id = result.episode.uuid
                        parts.append(last_episode_id)
                        await self._finalize_episode_evidence(
                            episode_uuid=result.episode.uuid,
                            user_id=request.userId,
                            session_id=request.sessionId,
                            posthog_trace_id=posthog_trace_id,
                            episode_content=chunk_content,
                            messages=chunk_messages,
                            closed_edges=[
                                edge.uuid
                                for edge in result.edges
                                if getattr(edge, "invalid_at", None)
                                and getattr(edge, "expired_at", None)
                                and (getattr(edge, "episodes", None) or [])[:1]
                                == [result.episode.uuid]
                            ],
                        )

                if failed_chunks > 0:
                    raise last_error or RuntimeError("One or more episode chunks failed")

                saved = False
                if synthesis and len(parts) == total_chunks and parts:
                    try:
                        with posthog_user_context(
                            request.userId, posthog_trace_id, request.sessionId
                        ):
                            saved = await asyncio.wait_for(
                                store_synthesis(
                                    self.graphiti,
                                    request.userId,
                                    parts,
                                    synthesis,
                                    start=min(m.timestamp for m in request.messages),
                                ),
                                timeout=25,
                            )
                    except Exception:
                        logger.warning("Could not save session synthesis, keeping episode evidence")
                elapsed_ms = (time.monotonic() - start_time) * 1000

                logger.info(
                    f"Successfully processed session {request.sessionId} "
                    f"for user {request.userId} "
                    f"({total_nodes} nodes, {total_edges} edges, "
                    f"{total_chunks} chunk(s), {skipped_chunks} skipped, {elapsed_ms:.0f}ms)"
                )
                set_span_attributes(
                    span,
                    {
                        "ingest.status": "completed",
                        "ingest.processing_time_ms": round(elapsed_ms, 1),
                        "ingest.nodes_extracted": total_nodes,
                        "ingest.edges_extracted": total_edges,
                        "ingest.chunks": total_chunks,
                        "ingest.skipped_chunks": skipped_chunks,
                        "ingest.recovered_chunks": recovered_chunks,
                        "ingest.episode_id": last_episode_id or "",
                        "duration_ms": round((time.monotonic() - start) * 1000, 2),
                    },
                )
                mark_span_success(span)

                # PostHog LLM Analytics
                capture_trace(
                    request.userId,
                    posthog_trace_id,
                    name="ingestion",
                    session_id=request.sessionId,
                    properties={
                        "pipeline": "ingestion",
                        "chunks": total_chunks,
                        "session_synthesis_saved": saved,
                    },
                )
                capture_span(
                    request.userId,
                    posthog_trace_id,
                    name="graphiti.add_episode",
                    input_data=episode_content[:2000],
                    output_data=f"{total_nodes} nodes, {total_edges} edges ({total_chunks} chunk(s))",
                    duration_ms=elapsed_ms,
                )

                if committed_chunks > 0 or skipped_chunks == 0 or recovered_chunks or saved:
                    await self._notify_hydration_changed(request.userId)
                complete_job(
                    job_id,
                    model=self.model,
                    processing_time_ms=round((time.monotonic() - start) * 1000, 1),
                    nodes_extracted=total_nodes,
                    edges_extracted=total_edges,
                    episode_id=last_episode_id,
                )

            except Exception as e:
                if committed_chunks > 0 or recovered_chunks:
                    await self._notify_hydration_changed(request.userId)
                category, code = classify_error(e)
                mark_span_error(
                    span,
                    e,
                    category=category,
                    code="GRAPH_PROCESSING_ERROR" if code == "UNEXPECTED_ERROR" else code,
                    extra_attributes={
                        "ingest.status": "failed",
                        "ingest.chunks": total_chunks,
                        "ingest.committed_chunks": committed_chunks,
                        "ingest.failed_chunks": failed_chunks,
                        "duration_ms": round((time.monotonic() - start) * 1000, 2),
                    },
                )
                logger.error(
                    f"Error processing session {request.sessionId}: {e}",
                    exc_info=True,
                )
                fail_job(job_id, error=str(e), code="GRAPH_PROCESSING_ERROR")

                # PostHog LLM Analytics (error)
                capture_trace(
                    request.userId,
                    posthog_trace_id,
                    name="ingestion",
                    session_id=request.sessionId,
                    properties={"pipeline": "ingestion", "chunks": total_chunks},
                )
                capture_span(
                    request.userId,
                    posthog_trace_id,
                    name="graphiti.add_episode",
                    input_data=episode_content[:2000],
                    duration_ms=(time.monotonic() - start) * 1000,
                    properties={"$ai_is_error": True, "$ai_error": str(e)[:500]},
                )

    async def _existing_episode(self, user_id: str, episode_name: str) -> dict | None:
        driver = getattr(self.graphiti, "driver", None)
        if driver is None or not hasattr(driver, "session"):
            return None
        # Fail the job on a lookup error. Treating a failed read as a missing
        # episode can duplicate relationships during a resubmission.
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (e:Episodic {group_id:$user_id, name:$episode_name, source:'message'})
                RETURN e.uuid AS uuid,
                    CASE WHEN e.recall_user_turns IS NULL OR e.continuity_v1 IS NULL
                         THEN e.content END AS content,
                    e.summary AS summary,e.recall_user_turns AS turns,
                    e.attachment_evidence AS documents,e.continuity_v1 IS NOT NULL AS indexed
                LIMIT 1
                """,
                user_id=user_id,
                episode_name=episode_name,
            )
            record = await result.single()
            return dict(record) if record else None

    async def _finalize_episode_evidence(
        self,
        *,
        episode_uuid: str,
        user_id: str,
        session_id: str,
        posthog_trace_id: str,
        episode_content: str,
        messages: list[IngestMessage],
        closed_edges: list[str] | None,
        existing: dict | None = None,
    ) -> None:
        existing = existing or {}
        summary = existing.get("summary")
        documents = existing.get("documents") or []
        turns = existing.get("turns")
        if turns is None:
            # Match the persisted transcript to the original user turns before
            # recovering a write interrupted between Graphiti and evidence storage.
            if existing and any(
                f"User: {msg.content}" not in episode_content
                for msg in messages
                if msg.role == "user"
            ):
                raise ValueError("Stored episode does not match submitted user turns")
            turns = bounded_user_turns([msg.content for msg in messages if msg.role == "user"])
            if not summary:
                summary = await self._episode_summary(
                    user_id, posthog_trace_id, session_id, episode_content
                )
            if self.vision is not None and not documents:
                documents = await extract_documents(
                    self.vision,
                    [img for msg in messages if msg.role == "user" for img in msg.images],
                    primary=self.vision_primary,
                    failover=self.vision_failover,
                )
            try:
                await asyncio.wait_for(
                    self._store_episode_evidence(
                        episode_uuid, user_id, summary, turns, closed_edges, documents
                    ),
                    timeout=SUMMARY_STORE_TIMEOUT_SECONDS,
                )
            except Exception:
                logger.warning("Optional episode evidence could not be saved", exc_info=True)
                return
        if existing.get("indexed"):
            return
        # Commit the ordinary digest first. An embedding outage must not lose lexical recall.
        if getattr(self.graphiti, "embedder", None):
            try:
                with posthog_user_context(user_id, posthog_trace_id, session_id):
                    await asyncio.wait_for(
                        index_episode(
                            self.graphiti,
                            user_id,
                            episode_uuid,
                            summary,
                            turns,
                            apply=True,
                            documents=documents,
                        ),
                        timeout=32,
                    )
            except Exception:
                logger.warning("Optional continuity index unavailable for this episode")

    async def _episode_summary(self, user_id, posthog_trace_id, session_id, episode_content):
        try:
            with posthog_user_context(user_id, posthog_trace_id, session_id):
                return await asyncio.wait_for(
                    self._summarize_episode(episode_content),
                    timeout=SUMMARY_TIMEOUT_SECONDS,
                )
        except Exception:
            logger.warning(
                "Optional episode summary failed; graph ingestion committed",
                exc_info=True,
            )
            return None

    async def _notify_hydration_changed(self, user_id: str) -> None:
        if self.hydration_changed is None:
            return
        try:
            await self.hydration_changed(user_id)
        except Exception:
            # Graph ingestion succeeded. /hydrate also bootstraps missing work.
            logger.exception("Could not enqueue hydration; next read will retry")

    def _bound_summary_input(self, episode_content: str) -> str:
        """Preserve both ends when a single episode exceeds SUMMARY_INPUT_LIMIT."""
        if len(episode_content) <= SUMMARY_INPUT_LIMIT:
            return episode_content
        marker = "\n\n[...]\n\n"
        half = (SUMMARY_INPUT_LIMIT - len(marker)) // 2
        head = episode_content[:half].rstrip()
        tail = episode_content[-half:].lstrip()
        return f"{head}{marker}{tail}"

    async def _summarize_episode(self, episode_content: str) -> str | None:
        """Summarize the bounded Graphiti input, with speaker labels intact."""
        text = self._bound_summary_input(episode_content)
        try:
            response = await self.graphiti.llm_client.generate_response(
                [
                    Message(role="system", content=SUMMARY_PROMPT),
                    Message(role="user", content=text),
                ],
                response_model=EpisodeSummary,
                model_size=ModelSize.small,
                max_tokens=1024,
                prompt_name="ingestion.episode_summary",
            )
            return response["summary"].strip() or None
        except Exception as e:
            logger.warning(f"Episode summarization failed: {e}")
            return None

    async def _store_episode_evidence(
        self,
        episode_uuid: str,
        user_id: str,
        summary: str | None,
        user_turns: list[str],
        closed_edges: list[str] | None,
        documents: list[str],
    ) -> None:
        async with self.graphiti.driver.session() as session:
            await session.run(
                """
                MATCH (e:Episodic {uuid: $uuid, group_id: $user_id, source:'message'})
                WHERE e.recall_user_turns IS NULL
                SET e.summary = coalesce(e.summary, $summary),
                    e.recall_user_turns = $user_turns,
                    e.recall_closed_edges = coalesce(e.recall_closed_edges, $closed_edges), e.attachment_evidence=CASE WHEN size($documents)>0 THEN $documents ELSE coalesce(e.attachment_evidence,[]) END
                """,
                uuid=episode_uuid,
                user_id=user_id,
                summary=summary,
                user_turns=user_turns,
                closed_edges=closed_edges,
                documents=documents,
            )

    def _should_ingest(self, messages: list[IngestMessage]) -> bool:
        """Check if the session meets minimum requirements for ingestion."""
        if len(messages) < MIN_MESSAGES:
            return False

        total_chars = sum(len(msg.content) for msg in messages)
        if total_chars < MIN_TOTAL_CHARS and not any(
            m.role == "user" and m.images for m in messages
        ):
            return False

        return True

    def _format_message_for_graphiti(self, msg: IngestMessage) -> str:
        if msg.role == "user":
            return f"User: {msg.content}" + (" [image attached]" if msg.images else "")
        content = msg.content
        if len(content) > ASSISTANT_TRUNCATE_LIMIT:
            content = content[:ASSISTANT_TRUNCATE_LIMIT] + "..."
        return f"Assistant: {content}"

    def _format_messages_for_graphiti(
        self, messages: list[IngestMessage], summaries=None, offset=0
    ) -> str:
        lines = []
        for turn, msg in enumerate(messages, offset + 1):
            if msg.role == "assistant" and summaries is not None:
                if turn in summaries:
                    lines.append(f"Assistant (summary, unverified): {summaries[turn]}")
                elif len(msg.content) <= ASSISTANT_TRUNCATE_LIMIT:
                    lines.append(self._format_message_for_graphiti(msg))
            else:
                lines.append(self._format_message_for_graphiti(msg))
        if messages and not lines:
            return self._format_message_for_graphiti(messages[0])
        return "\n\n".join(lines)

    def _group_turn_blocks(self, messages: list[IngestMessage]) -> list[list[IngestMessage]]:
        """Group each user message with its immediate assistant reply(s) so chunks split cleanly."""
        blocks: list[list[IngestMessage]] = []
        for msg in messages:
            if msg.role == "user" or not blocks:
                blocks.append([msg])
            else:
                blocks[-1].append(msg)
        return blocks

    def _pack_blocks(
        self,
        blocks: list[list[IngestMessage]],
        block_sizes: list[int],
        char_limit: int,
    ) -> list[list[IngestMessage]]:
        chunks: list[list[IngestMessage]] = []
        current: list[IngestMessage] = []
        current_size = 0
        for block, size in zip(blocks, block_sizes, strict=True):
            separator = 2 if current else 0
            if current and current_size + separator + size > char_limit:
                chunks.append(current)
                current = list(block)
                current_size = size
            else:
                current.extend(block)
                current_size += separator + size
        if current:
            chunks.append(current)
        return chunks

    def _chunk_messages(self, messages: list[IngestMessage]) -> list[list[IngestMessage]]:
        """Split long sessions into bounded turn-aligned chunks for reliable Graphiti extraction."""
        if not messages:
            return []
        formatted_total = self._format_messages_for_graphiti(messages)
        if len(formatted_total) <= INGEST_CHUNK_CHAR_LIMIT:
            return [messages]

        blocks = self._group_turn_blocks(messages)
        if len(blocks) == 1:
            return [messages]

        block_sizes = [len(self._format_messages_for_graphiti(block)) for block in blocks]
        chunks = self._pack_blocks(blocks, block_sizes, INGEST_CHUNK_CHAR_LIMIT)
        if len(chunks) > MAX_INGEST_CHUNKS:
            low = max(
                INGEST_CHUNK_CHAR_LIMIT,
                max(block_sizes),
                math.ceil(len(formatted_total) / MAX_INGEST_CHUNKS),
            )
            high = len(formatted_total)
            while low < high:
                mid = (low + high) // 2
                if len(self._pack_blocks(blocks, block_sizes, mid)) <= MAX_INGEST_CHUNKS:
                    high = mid
                else:
                    low = mid + 1
            chunks = self._pack_blocks(blocks, block_sizes, low)
        return chunks
