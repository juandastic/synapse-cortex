"""
Synapse Cortex - Main Application Entrypoint

A stateless REST API for knowledge graph operations and LLM interactions.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from graphiti_core.llm_client.config import LLMConfig
from neo4j import AsyncGraphDatabase

from app.api.routes import router
from app.core.cliproxy import CLIProxy
from app.core.config import (
    HYDRATION_MODEL,
    create_ai_studio_genai_client,
    create_genai_client,
    create_posthog_ai_studio_genai_client,
    create_posthog_genai_client,
    get_settings,
)
from app.core.gemini_failover import GeminiBackendFailover
from app.core.graphiti_client import create_graphiti
from app.core.graphiti_llm import OpenRouterGraphitiClient
from app.core.posthog import get_posthog, init_posthog, shutdown_posthog
from app.core.telemetry import setup_telemetry, shutdown_telemetry
from app.services.cache_manager import CacheManager
from app.services.consultative_generation import ConsultativeGenerationService
from app.services.generation import GenerationService
from app.services.graph import GraphService
from app.services.hydration import HydrationService
from app.services.hydration_compiler import HydrationCompiler
from app.services.hydration_store import HydrationStore
from app.services.ingestion import IngestionService
from app.services.medical_consultant import MedicalConsultantClient
from app.services.notion_correction import NotionCorrectionService
from app.services.notion_export import NotionExportService
from app.services.openrouter_generation import OpenRouterGenerationService
from app.services.persisted_hydration import PersistedHydration

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.

    Initializes database connections and services on startup,
    cleans up on shutdown.
    """
    settings = get_settings()
    if not settings.open_router_api_key:
        raise ValueError("OPEN_ROUTER_API_KEY is required for hydration compilation")
    logger.info("Starting Synapse Cortex...")

    # Initialize PostHog LLM Analytics (optional)
    init_posthog(settings)

    # Initialize Neo4j async driver
    neo4j_driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )

    # Verify Neo4j connection
    try:
        await neo4j_driver.verify_connectivity()
        logger.info("Connected to Neo4j")
    except Exception as e:
        logger.error(f"Failed to connect to Neo4j: {e}")
        raise

    # Google still serves chat, context caches and the existing embedding space.
    # The tracked client also supports Graphiti's optional Vertex rollback.
    posthog_client = get_posthog()
    if posthog_client:
        posthog_genai_client, raw_genai_client = create_posthog_genai_client(
            settings,
            posthog_client,
        )
        # The wrapper accepts task-local identity through its .aio.models shim.
        graphiti_client = posthog_genai_client
        generation_client = posthog_genai_client
        logger.info("Using PostHog-wrapped GenAI client for LLM analytics")
    else:
        raw_genai_client = create_genai_client(settings)
        graphiti_client = raw_genai_client
        generation_client = raw_genai_client

    proxy = CLIProxy.configured(settings)
    graphiti = create_graphiti(settings, raw_genai_client, graphiti_client, proxy=proxy)
    logger.info(
        "Graphiti initialized: provider=%s model=%s small_model=%s max_coroutines=%s",
        settings.graphiti_provider,
        settings.graphiti_model,
        settings.graphiti_small_model,
        settings.semaphore_limit,
    )

    # Build indices and constraints (safe to call multiple times, only creates if missing)
    await graphiti.build_indices_and_constraints()
    logger.info("Graphiti indices and constraints initialized")

    # Optional primary Google AI Studio client for chat & explicit caches,
    # falling back automatically to the default Vertex client when credits deplete.
    primary_generation_client = None
    primary_raw_genai_client = None
    gemini_failover = None
    if settings.gemini_primary_api_key:
        if posthog_client:
            primary_generation_client, primary_raw_genai_client = (
                create_posthog_ai_studio_genai_client(
                    settings.gemini_primary_api_key,
                    posthog_client,
                )
            )
        else:
            primary_raw_genai_client = create_ai_studio_genai_client(
                settings.gemini_primary_api_key
            )
            primary_generation_client = primary_raw_genai_client
        gemini_failover = GeminiBackendFailover(
            cooldown_seconds=settings.gemini_primary_cooldown_seconds,
        )
        logger.info(
            "Gemini chat primary backend enabled: AI Studio -> fallback Vertex AI (cooldown=%ds)",
            settings.gemini_primary_cooldown_seconds,
        )

    # Cache manager uses the raw client because the PostHog AsyncClient
    # wrapper does not expose the .caches API. Cache model MUST match the
    # chat model (Gemini caches are model-bound).
    cache_manager = CacheManager(
        raw_client=raw_genai_client,
        model=settings.chat_model,
        # 15 min aligns with typical in-session gap (median 4-7 min, p95 ~15 min).
        # Shorter TTL reduces post-session idle storage; fallback handles rare misses.
        default_ttl="900s",
        grounding_enabled=settings.grounding_enabled,
        primary_client=primary_raw_genai_client,
        failover=gemini_failover,
    )

    # Initialize services
    hydration_service = HydrationService(neo4j_driver)
    hydration_llm = OpenRouterGraphitiClient(
        LLMConfig(
            api_key=settings.open_router_api_key,
            model=HYDRATION_MODEL,
            small_model=HYDRATION_MODEL,
            max_tokens=16384,
        ),
        reasoning_effort="medium",
        proxy=proxy,
    )
    persisted = PersistedHydration(
        HydrationStore(neo4j_driver),
        HydrationCompiler(hydration_llm),
    )
    await persisted.start()
    hydration_service.persisted = persisted
    ingestion_service = IngestionService(
        graphiti,
        settings.graphiti_model,
        persisted.changed,
        synthesis_llm=hydration_llm,
        vision=raw_genai_client,
        vision_primary=primary_raw_genai_client,
        vision_failover=gemini_failover,
    )
    generation_service = GenerationService(
        generation_client,
        grounding_enabled=settings.grounding_enabled,
        primary_client=primary_generation_client,
        failover=gemini_failover,
    )
    graph_service = GraphService(neo4j_driver, graphiti, persisted.changed)
    notion_export_service = NotionExportService(
        hydration_service=hydration_service,
        settings=settings,
    )
    notion_correction_service = NotionCorrectionService(
        graphiti=graphiti,
        settings=settings,
        hydration_changed=persisted.changed,
    )

    # Store in app state for dependency injection
    app.state.neo4j_driver = neo4j_driver
    app.state.graphiti = graphiti
    app.state.cache_manager = cache_manager
    app.state.hydration_service = hydration_service
    app.state.ingestion_service = ingestion_service
    app.state.generation_service = generation_service
    app.state.openrouter_generation_service = OpenRouterGenerationService(
        settings.open_router_api_key,
        compact_history=settings.astra_compact_history,
        explicit_cache=settings.astra_explicit_cache,
        proxy=proxy,
    )
    app.state.medical_consultant = MedicalConsultantClient(
        settings.open_router_api_key,
        decision_model=settings.consultation_decision_model,
        model=settings.consultation_model,
        reasoning_effort=settings.consultation_reasoning_effort,
        timeout_seconds=settings.consultation_timeout_seconds,
        routing_timeout_seconds=settings.consultation_routing_timeout_seconds,
        search_enabled=settings.consultation_search_enabled,
    )
    app.state.consultative_generation_service = ConsultativeGenerationService(
        app.state.medical_consultant,
        generation_service,
        app.state.openrouter_generation_service,
        enabled=settings.consultation_enabled,
    )
    logger.info(
        "Consultation configured: enabled=%s decision_model=%s model=%s reasoning=%s search=%s",
        settings.consultation_enabled,
        settings.consultation_decision_model,
        settings.consultation_model,
        settings.consultation_reasoning_effort,
        settings.consultation_search_enabled,
    )
    app.state.graph_service = graph_service
    app.state.notion_export_service = notion_export_service
    app.state.notion_correction_service = notion_correction_service

    logger.info("Synapse Cortex started successfully")

    yield

    # Cleanup on shutdown
    logger.info("Shutting down Synapse Cortex...")
    await app.state.openrouter_generation_service.close()
    await persisted.close()
    await hydration_llm.close()
    await app.state.medical_consultant.close()
    await neo4j_driver.close()
    await graphiti.close()
    if isinstance(graphiti.llm_client, OpenRouterGraphitiClient):
        await graphiti.llm_client.close()
    if proxy:
        await proxy.close()
    shutdown_posthog()
    shutdown_telemetry()
    logger.info("Synapse Cortex shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Synapse Cortex",
    description="Cognitive backend for the Synapse AI Chat application",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(router)

# OpenTelemetry instrumentation (after app is fully configured)
setup_telemetry(app)
