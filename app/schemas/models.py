from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    field_validator,
    model_serializer,
    model_validator,
)

# =============================================================================
# Ingest Endpoint Models
# =============================================================================


class MemorySearchRequest(BaseModel):
    userId: str = Field(min_length=1, max_length=200, pattern=r"^[a-zA-Z0-9_-]+$")
    query: str = Field(min_length=1, max_length=1600, pattern=r"\S")


class IngestMessage(BaseModel):
    """A single message from a chat session."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: int = Field(..., description="Unix timestamp in milliseconds")
    images: list[str] = Field(default_factory=list, repr=False, exclude=True)


class IngestMetadata(BaseModel):
    """Metadata about the chat session."""

    sessionStartedAt: int = Field(..., description="Unix timestamp in milliseconds")
    sessionEndedAt: int = Field(..., description="Unix timestamp in milliseconds")
    messageCount: int


class IngestRequest(BaseModel):
    """Request body for the /ingest endpoint."""

    jobId: str = Field(..., description="Convex queue table _id for async tracking")
    userId: str
    sessionId: str
    messages: list[IngestMessage]
    metadata: IngestMetadata


class IngestResponseMetadata(BaseModel):
    """Metadata about the ingestion processing."""

    model: str = Field(..., description="Primary LLM model used for ingestion")
    processing_time_ms: float | None = Field(
        default=None, description="Wall-clock time for Graphiti processing"
    )
    nodes_extracted: int | None = Field(
        default=None, description="Number of entity nodes extracted"
    )
    edges_extracted: int | None = Field(
        default=None, description="Number of entity edges extracted"
    )
    episode_id: str | None = Field(default=None, description="UUID of the created episode")


class CompilationMetadataResponse(BaseModel):
    """V2 hydration metadata for GraphRAG deduplication."""

    is_partial: bool
    total_estimated_tokens: int
    included_node_ids: list[str]
    included_edge_ids: list[str]
    included_episode_ids: list[str] = Field(default_factory=list)
    compilation_revision: str | None = None


class IngestAcceptedResponse(BaseModel):
    """202 response for POST /ingest (async fire-and-forget)."""

    jobId: str
    status: Literal["processing", "skipped"]
    userKnowledgeCompilation: str | None = None
    compilationMetadata: CompilationMetadataResponse | None = None
    cacheName: str | None = Field(
        default=None,
        description="Gemini CachedContent resource name for the compilation (when caching is active)",
    )


class GraphStatsResponse(BaseModel):
    """Total graph statistics for the user's knowledge graph."""

    entity_count: int = Field(..., description="Total Entity nodes in the graph")
    relationship_count: int = Field(..., description="Total valid RELATES_TO edges")
    total_chars: int | None = Field(
        default=0, description="Sum of all entity summaries + relationship facts, when measured"
    )

    @model_serializer(mode="wrap")
    def omit_unmeasured_size(self, handler):
        data = handler(self)
        if self.total_chars is None:
            data.pop("total_chars", None)
        return data


class IngestStatusResponse(BaseModel):
    """Response for GET /ingest/status/{job_id}."""

    jobId: str
    status: Literal["processing", "completed", "failed"]
    userKnowledgeCompilation: str | None = None
    compilationMetadata: CompilationMetadataResponse | None = None
    graphStats: GraphStatsResponse | None = None
    metadata: IngestResponseMetadata | None = None
    cacheName: str | None = Field(
        default=None,
        description="Gemini CachedContent resource name for the compilation (when caching is active)",
    )
    error: str | None = None
    code: str | None = None


# =============================================================================
# Chat Completions Models (OpenAI-compatible)
# =============================================================================


class TextContentPart(BaseModel):
    """A text content part in a multimodal message."""

    type: Literal["text"]
    text: str


class ImageUrlData(BaseModel):
    """Image URL data."""

    url: str


class ImageUrlContentPart(BaseModel):
    """An image_url content part in a multimodal message."""

    type: Literal["image_url"]
    image_url: ImageUrlData


class PdfFile(BaseModel):
    filename: Literal["document.pdf"] = "document.pdf"
    file_data: str = Field(pattern=r"^https://[a-zA-Z0-9.-]+\.r2\.cloudflarestorage\.com/")


class PdfContentPart(BaseModel):
    type: Literal["file"]
    file: PdfFile


ContentPart = Annotated[
    Annotated[TextContentPart, Tag("text")]
    | Annotated[ImageUrlContentPart, Tag("image_url")]
    | Annotated[PdfContentPart, Tag("file")],
    Discriminator("type"),
]


class ChatMessage(BaseModel):
    """A message in the chat completion request."""

    role: Literal["system", "user", "assistant"]
    content: str | list[ContentPart]


class PreviousExchange(BaseModel):
    at_ms: int = Field(ge=0)
    user: str = Field(min_length=1, max_length=30000)
    assistant: str = Field(min_length=1, max_length=30000)


class PreviousSession(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    pending_ingest: bool = False
    exchanges: list[PreviousExchange] = Field(min_length=1, max_length=2)


class ChatCompletionRequest(BaseModel):
    """Request body for the /v1/chat/completions endpoint.

    The client sends ``system_instruction``, ``compilation``, and ``messages``
    as independent fields. The server inlines the compilation into the system
    prompt unless ``cache_name`` points at an active Gemini cache. The legacy
    shape (single ``role=system`` message) is still accepted.
    """

    messages: list[ChatMessage]
    previous_session: PreviousSession | None = Field(default=None, exclude=True, repr=False)
    _previous_context: str = PrivateAttr(default="")
    system_instruction: str | None = Field(
        default=None,
        description="Persona/behavior instructions.",
    )
    compilation: str | None = Field(
        default=None,
        description="User's compiled knowledge graph text. Sent even when "
        "cache_name is set so the server can fall back to inlining "
        "if the cache is stale.",
    )
    cache_name: str | None = Field(
        default=None,
        description="Gemini CachedContent resource name for the compilation.",
    )
    model: str = Field(default="openai/gpt-6.3-astra", description="Model to use for completion")

    @property
    def has_pdf(self) -> bool:
        return any(
            part.type == "file"
            for message in self.messages
            if isinstance(message.content, list)
            for part in message.content
        )

    @model_validator(mode="before")
    @classmethod
    def resolve_chat_defaults(cls, data: Any) -> Any:
        # Older Gemini clients may specify just the model or just the provider.
        if isinstance(data, dict):
            if data.get("provider") == "vertex" and "model" not in data:
                return {**data, "model": "gemini-4-neon"}
            if "provider" not in data and str(data.get("model", "")).startswith("gemini-"):
                return {**data, "provider": "vertex"}
        return data

    @field_validator("model")
    @classmethod
    def retire_hydrogen(cls, value: str) -> str:
        # Cover older clients and requests that were already queued during rollout.
        return "gemini-4-neon" if value == "gemini-4-hydrogen" else value

    provider: Literal["vertex", "openrouter"] = "openrouter"
    stream: bool = Field(default=True, description="Whether to stream the response")
    compilationMetadata: CompilationMetadataResponse | None = None
    user_id: str | None = Field(
        default=None, description="User/group ID for GraphRAG context retrieval"
    )
    session_id: str | None = Field(
        default=None, description="Convex session ID for PostHog $ai_session_id grouping"
    )
    trace_id: str | None = Field(
        default=None,
        description="Optional client-supplied PostHog $ai_trace_id for cross-service correlation",
    )
    trace_properties: dict[str, Any] | None = Field(
        default=None,
        description="Optional properties merged onto the PostHog $ai_trace (non-primitives ignored)",
    )
    rag_usage_fields: dict[str, object] = Field(default_factory=dict, exclude=True)
    posthog_trace_id: str = Field(default="", exclude=True)
    generation_stage: str = Field(default="response", exclude=True)
    # Server-side mutable state used by generation. Not part of the public API.
    cache_fallback_triggered: bool = Field(default=False, exclude=True)
    cache_fallback_error: str = Field(default="", exclude=True)


class ChatCompletionDelta(BaseModel):
    """Delta content in a streaming response chunk."""

    content: str | None = None
    role: str | None = None


class ChatCompletionChoice(BaseModel):
    """A choice in a streaming response chunk."""

    index: int
    delta: ChatCompletionDelta
    finish_reason: str | None = None


class GroundingSource(BaseModel):
    """A web source returned by Gemini Google Search grounding."""

    title: str = Field(..., description="Source title or domain")
    uri: str = Field(..., description="Grounding redirect URL returned by Gemini")


class UsageData(BaseModel):
    """Token usage statistics for a generation request (OpenAI-compatible)."""

    prompt_tokens: int = Field(..., description="Tokens in the input prompt")
    completion_tokens: int = Field(..., description="Tokens in the generated response")
    total_tokens: int = Field(..., description="Total tokens (prompt + completion)")
    thoughts_tokens: int | None = Field(
        default=None, description="Thinking tokens (Gemini 2.5+ models)"
    )
    cached_tokens: int | None = Field(default=None, description="Tokens served from cache")
    cost: float | None = Field(
        default=None, description="Generation cost in USD reported by the provider"
    )
    rag_enabled: bool | None = Field(
        default=None, description="Whether GraphRAG context retrieval ran"
    )
    rag_edges: int | None = Field(
        default=None, description="Episodic edges injected into the prompt"
    )
    rag_nodes: int | None = Field(default=None, description="Entity nodes injected into the prompt")
    rag_search_ms: float | None = Field(default=None, description="Graphiti search latency in ms")
    rag_context_chars: int | None = Field(
        default=None, description="Characters of RAG context injected"
    )
    cache_enabled: bool | None = Field(
        default=None, description="Whether explicit Gemini cache was used for this request"
    )
    cache_hit: bool | None = Field(
        default=None, description="Whether Gemini reported cached_content_token_count > 0"
    )
    cache_fallback_triggered: bool | None = Field(
        default=None, description="Whether a cache error forced fallback to full prompt"
    )
    grounding_enabled: bool = Field(
        default=True, description="Whether Google Search was available to Gemini"
    )
    grounding_used: bool = Field(
        default=False, description="Whether Gemini actually executed a grounded web search"
    )
    grounding_query_count: int = Field(
        default=0, description="Number of unique Google Search queries executed"
    )
    grounding_source_count: int = Field(
        default=0, description="Number of unique web sources returned"
    )
    grounding_support_count: int = Field(
        default=0, description="Number of answer segments backed by grounding sources"
    )
    grounding_search_entry_point: str | None = Field(
        default=None, description="Google-provided HTML/CSS for required Search Suggestions"
    )
    grounding_sources: list[GroundingSource] = Field(
        default_factory=list, description="Web sources returned by Gemini"
    )


class ChatCompletionChunk(BaseModel):
    """A single chunk in a streaming chat completion response."""

    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageData | None = None


# =============================================================================
# Hydrate Endpoint Models (Debug/Read-only)
# =============================================================================


class HydrateRequest(BaseModel):
    """Request body for the /hydrate endpoint."""

    userId: str
    version: Literal["v1", "v2"] = "v1"


class HydrateResponse(BaseModel):
    """Response body for the /hydrate endpoint."""

    success: bool
    userKnowledgeCompilation: str | None = None
    compilationMetadata: CompilationMetadataResponse | None = None
    graphStats: GraphStatsResponse | None = None
    cacheName: str | None = Field(
        default=None,
        description="Gemini CachedContent resource name for the compilation (when caching is active)",
    )
    error: str | None = None
    code: str | None = None


# =============================================================================
# Graph Explorer Models (Memory Visualization & Correction)
# =============================================================================


class GraphNode(BaseModel):
    """A node in the knowledge graph visualization."""

    id: str = Field(..., description="Unique node identifier (entity name)")
    name: str = Field(..., description="Display name for the node")
    val: int = Field(..., description="Number of connections (controls node size)")
    summary: str = Field(..., description="Entity summary from Graphiti")


class GraphLink(BaseModel):
    """A link (edge) in the knowledge graph visualization."""

    source: str = Field(..., description="Source node ID")
    target: str = Field(..., description="Target node ID")
    label: str = Field(..., description="Relationship type (e.g. RELATES_TO)")
    fact: str | None = Field(default=None, description="Fact associated with the relationship")


class GraphResponse(BaseModel):
    """Response body for the GET /v1/graph/{group_id} endpoint."""

    nodes: list[GraphNode]
    links: list[GraphLink]


class GraphCorrectionRequest(BaseModel):
    """Request body for the POST /v1/graph/correction endpoint."""

    group_id: str = Field(..., description="User/group ID whose memory to correct")
    correction_text: str = Field(..., description="Natural language correction to apply")


class GraphCorrectionResponse(BaseModel):
    """Response body for the POST /v1/graph/correction endpoint."""

    success: bool
    error: str | None = None
    code: str | None = None


# =============================================================================
# Health Check Models
# =============================================================================


class HealthResponse(BaseModel):
    """Response body for the /health endpoint."""

    status: str = "ok"
    service: str = "synapse-cortex"


# =============================================================================
# Notion Export Models
# =============================================================================


class NotionExportRequest(BaseModel):
    """Request body for the POST /v1/notion/export endpoint."""

    userId: str
    notionToken: str = Field(..., description="Notion internal integration secret")
    pageName: str = Field(..., description="Name of the parent Notion page to export under")
    language: str = Field(
        default="English", description="Output language for all generated Notion content"
    )


class NotionExportAcceptedResponse(BaseModel):
    """202 response for POST /v1/notion/export (async fire-and-forget)."""

    jobId: str
    status: Literal["processing"] = "processing"
    pageId: str = Field(..., description="Resolved Notion parent page ID")


class NotionExportProgress(BaseModel):
    """Current pipeline progress included in status polling responses."""

    currentStep: str
    categoriesDesigned: int | None = None
    entriesExtracted: int | None = None
    databasesCreated: int | None = None


class NotionExportResult(BaseModel):
    """Final result payload when the export completes successfully."""

    databaseIds: dict[str, str]
    summaryPageUrl: str | None = None
    categoriesCount: int
    entriesCount: int
    durationMs: float


class NotionExportStatusResponse(BaseModel):
    """Response for GET /v1/notion/export/status/{job_id}."""

    jobId: str
    status: Literal["processing", "completed", "failed"]
    progress: NotionExportProgress | None = None
    result: NotionExportResult | None = None
    error: str | None = None
    code: str | None = None


# =============================================================================
# Notion Correction Import Models
# =============================================================================


class NotionCorrectionRequest(BaseModel):
    """Request body for the POST /v1/notion/corrections endpoint."""

    userId: str
    notionToken: str = Field(..., description="Notion internal integration secret")
    pageName: str = Field(
        ..., description="Name of the parent Notion page containing exported databases"
    )
    language: str = Field(
        default="English", description="Language for extracted facts and summaries"
    )


class NotionCorrectionAcceptedResponse(BaseModel):
    """202 response for POST /v1/notion/corrections (async fire-and-forget)."""

    jobId: str
    status: Literal["processing"] = "processing"
    pageId: str = Field(..., description="Resolved Notion parent page ID")


class NotionCorrectionProgress(BaseModel):
    """Current pipeline progress included in correction status polling responses."""

    currentStep: str
    databasesScanned: int | None = None
    correctionsFound: int | None = None
    correctionsApplied: int | None = None
    correctionsFailed: int | None = None


class NotionCorrectionResult(BaseModel):
    """Final result payload when the correction import completes successfully."""

    correctionsFound: int
    correctionsApplied: int
    correctionsFailed: int
    failedCorrections: list[dict] | None = None
    durationMs: float


class NotionCorrectionStatusResponse(BaseModel):
    """Response for GET /v1/notion/corrections/status/{job_id}."""

    jobId: str
    status: Literal["processing", "completed", "failed"]
    progress: NotionCorrectionProgress | None = None
    result: NotionCorrectionResult | None = None
    error: str | None = None
    code: str | None = None
