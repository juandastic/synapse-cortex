"""
Hydration Service - Builds user knowledge compilation from Neo4j.

Uses direct Cypher queries (bypassing Graphiti) for performance.
Implements degree-based filtering to prioritize well-connected entities.

Supports two compilation strategies:
  v1 (default) - Full dump, no budget constraints
  v2 - Cascading waterfill allocation with token budget
"""

import asyncio
import time
from typing import Literal

from neo4j import AsyncDriver
from opentelemetry import trace

from app.core.observability import (
    anonymize_id,
    classify_error,
    mark_span_error,
    mark_span_success,
    set_span_attributes,
)
from app.services.cache_manager import IMPLICIT_CACHE_ONLY_MODELS
from app.services.hydration_compiler import SESSION_HEADER
from app.services.hydration_result import GraphStats, HydrationResult
from app.services.hydration_v2 import HydrationV2Engine

# Default minimum connections for entity inclusion (filters long-tail noise)
DEFAULT_MIN_DEGREE = 2


# Cypher: Fetch entity definitions ordered by connectivity (most connected first)
FETCH_ENTITIES_QUERY = """
MATCH (n:Entity)-[r:RELATES_TO]-(other:Entity)
WHERE n <> other
  AND n.group_id = $group_id
  AND n.summary IS NOT NULL
  AND n.summary <> ""
WITH n, count(r) AS degree
WHERE degree >= $min_degree
RETURN n.name AS name, n.summary AS summary, degree
ORDER BY degree DESC
"""

# Cypher: Total graph counts + total content size (unfiltered, for memory stats & pricing)
TOTAL_GRAPH_COUNTS_QUERY = """
MATCH (n:Entity {group_id: $group_id})
WHERE n.summary IS NOT NULL AND n.summary <> ""
WITH count(n) AS entity_count,
     sum(size(coalesce(n.summary, ""))) AS entity_chars
OPTIONAL MATCH ()-[r:RELATES_TO {group_id: $group_id}]-()
WHERE r.invalid_at IS NULL OR r.invalid_at > datetime()
  AND NOT 'Episode' IN labels(startNode(r))
  AND NOT 'Episode' IN labels(endNode(r))
WITH entity_count, entity_chars,
     count(DISTINCT r) AS relationship_count,
     sum(size(coalesce(r.fact, ""))) AS rel_chars
RETURN entity_count, relationship_count, entity_chars + rel_chars AS total_chars
"""

# Cypher: Fetch relationships with temporal context
FETCH_RELATIONSHIPS_QUERY = """
MATCH (source:Entity)-[r:RELATES_TO]->(target:Entity)
WHERE r.group_id = $group_id
  AND (r.invalid_at IS NULL OR r.invalid_at > datetime())
  AND NOT 'Episode' IN labels(source)
  AND NOT 'Episode' IN labels(target)
RETURN 
    source.name AS source_name,
    r.name AS relation_name,
    target.name AS target_name,
    r.fact AS fact,
    r.valid_at AS valid_at,
    r.invalid_at AS invalid_at
ORDER BY r.valid_at DESC
"""


def _compact_date(value: object) -> str:
    """Extract YYYY-MM-DD from Neo4j DateTime or ISO string."""
    return str(value)[:10]


class HydrationService:
    """Service for building user knowledge compilation from the knowledge graph."""

    def __init__(self, driver: AsyncDriver, min_degree: int = DEFAULT_MIN_DEGREE):
        self.driver = driver
        self.min_degree = min_degree
        self.persisted = None

    async def refresh_chat_compilation(self, request) -> bool:
        """Pick up a newly published revision without waiting for a new session.

        Existing v1 and legacy clients retain their contract.
        A revoked published snapshot must never survive through the client's cache.
        """
        if (
            self.persisted is None
            or not request.user_id
            or not request.compilation
            or request.compilationMetadata is None
        ):
            return False
        old_revision = getattr(request.compilationMetadata, "compilation_revision", None)
        try:
            state, published = await asyncio.wait_for(
                self.persisted.store.chat_read(request.user_id, old_revision), timeout=0.25
            )
        except Exception:
            # A synthesis depends on multiple original episodes. Never reuse
            # that cached text if its eligibility could not be checked.
            if SESSION_HEADER not in request.compilation:
                return False
            state, published = "revoked", None
        from dataclasses import asdict

        from app.schemas.models import CompilationMetadataResponse

        if state in {"revoked", "absent"} and (
            old_revision or SESSION_HEADER in request.compilation
        ):
            request.compilation = None
            request.cache_name = None
            # Retrieval can still supply current active facts. Never rebuild
            # the entire v2 context in the chat's latency-sensitive path.
            request.compilationMetadata = CompilationMetadataResponse(
                is_partial=True,
                total_estimated_tokens=0,
                included_node_ids=[],
                included_edge_ids=[],
            )
            return True
        if state != "updated" or published is None:
            return False

        unchanged = request.compilation == published.compilation_text
        request.compilationMetadata = (
            CompilationMetadataResponse(**asdict(published.metadata))
            if published.metadata is not None
            else None
        )
        if unchanged:
            return False
        request.compilation = published.compilation_text
        request.cache_name = (
            published.provider_cache_name
            if request.provider == "vertex"
            and request.model == published.provider_cache_model
            and request.model not in IMPLICIT_CACHE_ONLY_MODELS
            else None
        )
        return True

    async def build_user_knowledge(
        self,
        user_id: str,
        version: Literal["v1", "v2"] = "v1",
    ) -> HydrationResult:
        if version == "v2" and self.persisted is not None:
            published = await self.persisted.read(user_id)
            if published is not None:
                return published
        graph_stats = await self.fetch_graph_stats(user_id)

        if version == "v2":
            engine = HydrationV2Engine(self.driver, self.min_degree)
            result = await engine.build(user_id)
        else:
            result = await self._build_v1(user_id)
        result.graph_stats = graph_stats
        return result

    async def _build_v1(self, user_id: str) -> HydrationResult:
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(
            "hydration.build_user_knowledge",
            attributes={
                "hydrate.user_id": anonymize_id(user_id),
                "hydrate.version": "v1",
                "hydrate.min_degree": self.min_degree,
            },
        ) as span:
            start = time.monotonic()
            try:
                definitions = await self._fetch_entity_definitions(user_id)
                relationships = await self._fetch_relationships(user_id)

                if not definitions and not relationships:
                    set_span_attributes(
                        span,
                        {
                            "hydrate.definitions_count": 0,
                            "hydrate.relationships_count": 0,
                            "hydrate.compilation_size_chars": 0,
                            "duration_ms": round((time.monotonic() - start) * 1000, 2),
                        },
                    )
                    mark_span_success(span)
                    return HydrationResult(compilation_text="")

                compilation = self._format_compilation(definitions, relationships)
                set_span_attributes(
                    span,
                    {
                        "hydrate.definitions_count": len(definitions),
                        "hydrate.relationships_count": len(relationships),
                        "hydrate.compilation_size_chars": len(compilation),
                        "duration_ms": round((time.monotonic() - start) * 1000, 2),
                    },
                )
                mark_span_success(span)
                return HydrationResult(compilation_text=compilation)
            except Exception as e:
                category, code = classify_error(e)
                mark_span_error(span, e, category=category, code=code)
                raise

    async def _fetch_entity_definitions(self, group_id: str) -> list[str]:
        """
        Fetch entity definitions ordered by connectivity.

        Only includes entities with at least min_degree connections,
        filtering out long-tail noise.
        """
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(
            "db.cypher.fetch_entities",
            attributes={
                "db.system": "neo4j",
                "db.query_type": "fetch_entities",
                "hydrate.group_id": anonymize_id(group_id),
            },
        ) as span:
            start = time.monotonic()
            try:
                async with self.driver.session() as session:
                    result = await session.run(
                        FETCH_ENTITIES_QUERY,
                        group_id=group_id,
                        min_degree=self.min_degree,
                    )
                    records = await result.data()
            except Exception as e:
                category, code = classify_error(e)
                mark_span_error(span, e, category=category, code=code)
                raise

            lines = []
            for record in records:
                name = record.get("name", "")
                summary = record.get("summary", "")
                if name and summary:
                    lines.append(f"- **{name}**: {summary}")

            set_span_attributes(
                span,
                {
                    "db.records_returned": len(records),
                    "hydrate.definitions_count": len(lines),
                    "db.query_duration_ms": round((time.monotonic() - start) * 1000, 2),
                },
            )
            mark_span_success(span)
            return lines

    async def _fetch_relationships(self, group_id: str) -> list[str]:
        """
        Fetch relationships with facts and temporal context.

        Returns formatted relationship lines including verb, fact, and timestamps.
        """
        tracer = trace.get_tracer(__name__)
        with tracer.start_as_current_span(
            "db.cypher.fetch_relationships",
            attributes={
                "db.system": "neo4j",
                "db.query_type": "fetch_relationships",
                "hydrate.group_id": anonymize_id(group_id),
            },
        ) as span:
            start = time.monotonic()
            try:
                async with self.driver.session() as session:
                    result = await session.run(
                        FETCH_RELATIONSHIPS_QUERY,
                        group_id=group_id,
                    )
                    records = await result.data()
            except Exception as e:
                category, code = classify_error(e)
                mark_span_error(span, e, category=category, code=code)
                raise

            lines = []
            for record in records:
                source = record.get("source_name", "")
                target = record.get("target_name", "")
                verb = self._format_relation_name(record.get("relation_name"))
                fact = record.get("fact")
                valid_at = record.get("valid_at")
                invalid_at = record.get("invalid_at")

                if not source or not target:
                    continue

                line = f"- {source} {verb} {target}"

                if fact:
                    line += f': "{fact}"'

                temporal_parts = []
                if valid_at:
                    temporal_parts.append(f"since: {_compact_date(valid_at)}")
                if invalid_at:
                    temporal_parts.append(f"until: {_compact_date(invalid_at)}")
                if temporal_parts:
                    line += f" [{', '.join(temporal_parts)}]"

                lines.append(line)

            set_span_attributes(
                span,
                {
                    "db.records_returned": len(records),
                    "hydrate.relationships_count": len(lines),
                    "db.query_duration_ms": round((time.monotonic() - start) * 1000, 2),
                },
            )
            mark_span_success(span)
            return lines

    async def fetch_graph_stats(self, group_id: str) -> GraphStats:
        """
        Fetch total entity and relationship counts for the user's graph.

        These are unfiltered totals (no min_degree filter) for the Memory Pulse UI.
        Uses a cheap indexed COUNT query.
        """
        try:
            async with self.driver.session() as session:
                result = await session.run(
                    TOTAL_GRAPH_COUNTS_QUERY,
                    group_id=group_id,
                )
                record = await result.single()

            if record:
                return GraphStats(
                    entity_count=record["entity_count"] or 0,
                    relationship_count=record["relationship_count"] or 0,
                    total_chars=record["total_chars"] or 0,
                )
            return GraphStats(entity_count=0, relationship_count=0, total_chars=0)
        except Exception:
            # Graceful degradation — stats are non-critical
            return GraphStats(entity_count=0, relationship_count=0, total_chars=0)

    @staticmethod
    def _format_relation_name(name: str | None) -> str:
        """Convert relation name to readable verb (e.g., WORKS_WITH -> works with)."""
        if not name:
            return "relates to"
        return name.replace("_", " ").lower()

    @staticmethod
    def _format_compilation(definitions: list[str], relationships: list[str]) -> str:
        """
        Format definitions and relationships into a structured compilation.

        Output format optimized for LLM consumption with clear sections.
        """
        sections = []

        if definitions:
            sections.append(
                "#### 1. CONCEPTUAL DEFINITIONS & IDENTITY ####\n"
                "# (Understanding what these concepts mean specifically for this user)\n"
                + "\n".join(definitions)
            )

        if relationships:
            sections.append(
                "#### 2. RELATIONAL DYNAMICS & CAUSALITY ####\n"
                "# (How these concepts interact and evolve over time)\n" + "\n".join(relationships)
            )

        if not sections:
            return ""

        content = "\n\n".join(sections)

        # Add stats footer
        total_chars = sum(len(d) for d in definitions) + sum(len(r) for r in relationships)
        est_tokens = total_chars // 4
        stats = f"\n\n### STATS ###\n# Definitions: {len(definitions)} | Relations: {len(relationships)} | Est. Tokens: ~{est_tokens}"

        return content + stats
