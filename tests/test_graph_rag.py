import asyncio
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_utils import fulltext_query

from app.schemas.models import ChatCompletionRequest, ChatMessage, CompilationMetadataResponse
from app.services.episode_recall import recall_episode_excerpts
from app.services.graph_rag import build_search_query, maybe_run_graph_rag


def episode_driver(episodes=()):
    return SimpleNamespace(
        search_interface=SimpleNamespace(
            episode_fulltext_search=AsyncMock(return_value=list(episodes))
        )
    )


def saved_episode(content, owner="owner", source=EpisodeType.message):
    return SimpleNamespace(
        group_id=owner,
        source=source,
        content=content,
        entity_edges=[],
        valid_at=datetime(2026, 12, 3),
    )


def chat_request(**overrides):
    return ChatCompletionRequest(
        **{
            "user_id": "owner",
            "system_instruction": "Be kind",
            "compilation": "Already compiled memories",
            "compilationMetadata": CompilationMetadataResponse(
                is_partial=True,
                total_estimated_tokens=100,
                included_node_ids=["known-node"],
                included_edge_ids=["known-edge"],
            ),
            "messages": [ChatMessage(role="user", content="What about my hobby?")],
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"user_id": None}, "no_user_id"),
        ({"compilationMetadata": None}, "no_compilation_metadata"),
        (
            {
                "compilationMetadata": CompilationMetadataResponse(
                    is_partial=False,
                    total_estimated_tokens=100,
                    included_node_ids=[],
                    included_edge_ids=[],
                )
            },
            "graph_fully_loaded",
        ),
    ],
)
async def test_skips_retrieval_when_it_cannot_add_memory(overrides, reason):
    graph = SimpleNamespace(search_=AsyncMock())
    request = chat_request(**overrides)
    original = request.model_dump()
    outcome = await maybe_run_graph_rag(request, graph)
    assert not outcome.enabled
    assert outcome.skip_reason == reason
    graph.search_.assert_not_awaited()
    assert request.model_dump() == original


async def test_search_is_scoped_to_user_and_deduplicates_compiled_memory():
    graph = SimpleNamespace(
        driver=episode_driver(),
        search_=AsyncMock(
            return_value=SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid="known-edge", name="LIVES_IN", fact="already known", valid_at=None
                    ),
                    SimpleNamespace(
                        uuid="new-edge", name="ENJOYS", fact="likes hiking", valid_at=None
                    ),
                ],
                nodes=[
                    SimpleNamespace(uuid="known-node", name="Old city", summary="already known"),
                    SimpleNamespace(
                        uuid="new-node", name="Mountain", summary="weekend destination"
                    ),
                ],
            )
        ),
    )
    request = chat_request()
    original_messages = [message.model_dump() for message in request.messages]
    outcome = await maybe_run_graph_rag(request, graph)
    assert outcome.enabled
    assert outcome.result.injected_edges_count == 1
    assert outcome.result.injected_nodes_count == 1
    assert graph.search_.await_args.kwargs["group_ids"] == ["owner"]
    assert "Be kind" in request.system_instruction
    assert "likes hiking" in request.system_instruction
    assert "weekend destination" in request.system_instruction
    assert "already known" not in request.system_instruction
    assert request.compilation == "Already compiled memories"
    assert [message.model_dump() for message in request.messages] == original_messages


async def test_legacy_messages_receive_memory_without_mutating_original_history():
    graph = SimpleNamespace(
        driver=episode_driver(),
        search_=AsyncMock(
            return_value=SimpleNamespace(
                edges=[
                    SimpleNamespace(uuid="new", name="ENJOYS", fact="likes hiking", valid_at=None)
                ],
                nodes=[],
            )
        ),
    )
    system = ChatMessage(role="system", content="Original persona")
    user = ChatMessage(role="user", content="Hello")
    request = chat_request(system_instruction=None, messages=[system, user])
    await maybe_run_graph_rag(request, graph)
    assert system.content == "Original persona"
    assert len(request.messages) == 2
    assert request.messages[0].role == "system"
    assert "Original persona" in request.messages[0].content
    assert "likes hiking" in request.messages[0].content
    assert request.messages[1] == user


async def test_retrieval_failure_keeps_chat_available_and_preserves_request():
    graph = SimpleNamespace(
        driver=episode_driver(), search_=AsyncMock(side_effect=RuntimeError("Neo4j unavailable"))
    )
    request = chat_request()
    original = request.model_dump()
    outcome = await maybe_run_graph_rag(request, graph)
    assert not outcome.enabled
    assert outcome.skip_reason == "error"
    assert request.model_dump() == original


def test_short_followup_search_keeps_recent_context_and_excludes_system_and_images():
    messages = [
        ChatMessage(role="user", content="Old unrelated topic"),
        ChatMessage(role="system", content="Secret system instructions"),
        ChatMessage(
            role="user",
            content=[
                {"type": "image_url", "image_url": {"url": "https://example.com/photo.png"}},
                {"type": "text", "text": "My trip to Bogota"},
            ],
        ),
        ChatMessage(role="assistant", content="How was the hike?"),
        ChatMessage(role="user", content="Why?"),
    ]
    query = build_search_query(messages)
    assert "Bogota" in query
    assert "hike" in query
    assert "Why?" in query
    assert "Secret" not in query
    assert "photo.png" not in query
    assert "unrelated" not in query


def test_long_history_cannot_disable_bm25_or_drown_out_current_user():
    question = "¿Recuerdas lo que te conté sobre mi familia en la boda?"
    messages = [
        ChatMessage(role="user", content="contexto anterior " * 120),
        ChatMessage(role="assistant", content="interpretación del asistente " * 200),
        ChatMessage(role="user", content=question),
    ]
    query = build_search_query(messages)
    assert query.startswith(question)
    assert "interpretación" not in query
    driver = SimpleNamespace(provider=GraphProvider.NEO4J, fulltext_syntax="")
    assert fulltext_query(query, ["owner"], driver)


def test_long_user_turn_keeps_the_question_at_the_end():
    question = "¿Qué te conté de mi familia en la boda?"
    messages = [ChatMessage(role="user", content=("contexto previo " * 260) + question)]
    query = build_search_query(messages)
    assert query.endswith(question)
    driver = SimpleNamespace(provider=GraphProvider.NEO4J, fulltext_syntax="")
    assert fulltext_query(query, ["owner"], driver)


async def test_episode_recall_uses_only_matching_user_text_and_keeps_group_scope():
    driver = episode_driver(
        [
            saved_episode("User: I felt excluded at the wedding.", owner="other"),
            saved_episode("User: I felt excluded at the wedding.", source=EpisodeType.text),
            saved_episode("User: Let's talk later.\n\nAssistant: Wedding advice and assumptions."),
            saved_episode(
                "User: I felt excluded by my family at the wedding."
                "\n\nAssistant: They must have planned it."
                "\n\nUser: I also worried about my appearance."
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(
        driver, "Family and appearance at the wedding", "owner"
    )
    assert len(excerpts) == 1
    assert "[Conversation 2026-12-03]" in excerpts[0]
    assert "I felt excluded by my family at the wedding." in excerpts[0]
    assert "I also worried about my appearance." in excerpts[0]
    assert "planned it" not in excerpts[0]
    search = driver.search_interface.episode_fulltext_search
    search.assert_awaited_once()
    assert search.await_args.args[3] == ["owner"]


@pytest.mark.parametrize("mode", ["no_edges", "timeout"])
async def test_chat_retrieves_episode_without_graph_edges(mode, monkeypatch):
    monkeypatch.setattr("app.services.graph_rag.RAG_TIMEOUT_SECONDS", 0.01)
    span = Mock()
    monkeypatch.setattr("app.services.graph_rag.capture_span", span)
    cancelled = asyncio.Event()

    async def graph_search(*args, **kwargs):
        if mode == "no_edges":
            return SimpleNamespace(edges=[], nodes=[])
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    graph = SimpleNamespace(
        driver=episode_driver(
            [saved_episode("User: I felt invisible to my family at the wedding.")]
        ),
        search_=AsyncMock(side_effect=graph_search),
    )
    request = chat_request(
        messages=[ChatMessage(role="user", content="What did I tell you about the wedding?")]
    )
    outcome = await maybe_run_graph_rag(request, graph)
    assert outcome.enabled
    assert outcome.result.has_context
    assert "I felt invisible to my family at the wedding." in request.system_instruction
    assert "later corrections precedence" in request.system_instruction
    assert span.call_args.kwargs["output_data"][0]["content"] == "(conversation excerpts found)"
    assert request.compilation == "Already compiled memories"
    assert cancelled.is_set() == (mode == "timeout")


async def test_episode_timeout_keeps_fast_graph_results(monkeypatch):
    monkeypatch.setattr("app.services.episode_recall.EPISODE_SEARCH_TIMEOUT_SECONDS", 0.01)
    driver = episode_driver()
    cancelled = asyncio.Event()

    async def slow_episode_search(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    driver.search_interface.episode_fulltext_search.side_effect = slow_episode_search
    graph = SimpleNamespace(
        driver=driver,
        search_=AsyncMock(
            return_value=SimpleNamespace(
                edges=[SimpleNamespace(uuid="new", name="ENJOYS", fact="hiking", valid_at=None)],
                nodes=[],
            )
        ),
    )
    request = chat_request()
    outcome = await maybe_run_graph_rag(request, graph)
    assert cancelled.is_set()
    assert outcome.enabled
    assert "hiking" in request.system_instruction
