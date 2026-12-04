import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.search.search_utils import fulltext_query

from app.schemas.models import ChatCompletionRequest, ChatMessage, CompilationMetadataResponse
from app.services.episode_recall import recall_episode_excerpts
from app.services.graph_rag import build_search_query, maybe_run_graph_rag


def episode_driver(episodes=()):
    return SimpleNamespace(
        provider=GraphProvider.NEO4J,
        fulltext_syntax="",
        execute_query=AsyncMock(return_value=(list(episodes), None, None)),
    )


def saved_episode(content="", owner="owner", user_turns=None, date="2026-12-03"):
    return {"owner": owner, "date": date, "legacy_content": content, "user_turns": user_turns}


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
    graph = SimpleNamespace(driver=episode_driver(), search_=AsyncMock())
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


async def test_short_followup_keeps_graph_context_out_of_episode_search():
    graph = SimpleNamespace(
        driver=episode_driver(),
        search_=AsyncMock(return_value=SimpleNamespace(edges=[], nodes=[])),
    )
    request = chat_request(
        messages=[
            ChatMessage(role="user", content="Familia en mi boda"),
            ChatMessage(role="assistant", content="La conversación sobre tu familia"),
            ChatMessage(role="user", content="Cuéntame más del vuelo"),
        ]
    )

    await maybe_run_graph_rag(request, graph)

    assert "boda" in graph.search_.await_args.args[0]
    episode_query = graph.driver.execute_query.await_args.kwargs["query"]
    assert "boda" not in episode_query
    assert "familia" not in episode_query
    assert "vuelo" in episode_query


@pytest.mark.parametrize("query", ["Listo", "Ok", "Perfecto", "Sure", "Cuéntame más"])
async def test_acknowledgment_does_not_search_past_episodes(query):
    driver = episode_driver([saved_episode(user_turns=[f"{query}, voy a la boda."])])

    assert await recall_episode_excerpts(driver, query, "owner") == []
    driver.execute_query.assert_not_called()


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
    assert "contexto anterior" not in query
    driver = SimpleNamespace(provider=GraphProvider.NEO4J, fulltext_syntax="")
    assert fulltext_query(query, ["owner"], driver)


def test_long_user_turn_keeps_the_question_at_the_end():
    question = "¿Qué te conté de mi familia en la boda?"
    messages = [ChatMessage(role="user", content=("contexto previo " * 260) + question)]
    query = build_search_query(messages)
    assert query.endswith(question)
    driver = SimpleNamespace(provider=GraphProvider.NEO4J, fulltext_syntax="")
    assert fulltext_query(query, ["owner"], driver)


async def test_episode_recall_preserves_typed_turns_and_only_the_safe_legacy_prefix():
    driver = episode_driver(
        [
            saved_episode("User: I felt excluded at the wedding.", owner="other"),
            saved_episode("Assistant: Wedding example.\n\nUser: Incorrect wedding quote."),
            saved_episode(
                "User: I liked the wedding.\n\nAssistant: An example.\n\nUser: A fake quote.",
                date="2025-12-03",
            ),
            saved_episode(
                user_turns=[
                    "I felt excluded by my family at the wedding.",
                    "I also worried about my appearance.",
                ]
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(
        driver, "Family and appearance at the wedding", "owner"
    )
    assert len(excerpts) == 1
    assert "I felt excluded by my family at the wedding." in excerpts[0]
    assert "I also worried about my appearance." in excerpts[0]
    assert "Incorrect" not in excerpts[0]

    legacy = await recall_episode_excerpts(driver, "wedding quote", "owner")
    assert legacy == []

    params = driver.execute_query.await_args.kwargs
    assert params["user"] == "owner"
    assert params["routing_"] == "r"
    assert params["limit"] < params["scan_limit"]
    assert "source:text" in params["correction_query"]
    assert params["max_turns"] * params["max_turn_chars"] <= 30_000


async def test_episode_recall_reranks_and_preserves_short_names_and_accents():
    driver = episode_driver(
        [
            saved_episode(user_turns=["I saw Ana."], date="2026-12-05"),
            saved_episode(user_turns=["I went to a wedding."], date="2026-12-05"),
            saved_episode(
                user_turns=[("contexto " * 50) + "En la boda vi a Ana. También estaba mi mamá."]
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(
        driver, "¿Qué te dije de Ana y mama en la boda?", "owner"
    )
    assert len(excerpts) == 1
    assert "En la boda vi a Ana." in excerpts[0]
    assert "mi mamá." in excerpts[0]

    driver = episode_driver([saved_episode(user_turns=["My MRI was on Monday."])])
    assert await recall_episode_excerpts(driver, "What did I say about my MRI?", "owner")


@pytest.mark.parametrize(
    ("query", "message", "indexed_spelling"),
    [
        ("¿Te acuerdas de mi tío?", "Visité a mi tío.", "tío"),
        ("¿Qué comenté de mi compañía?", "Cerré mi compañía.", "compañía"),
        ("Do you recall the wedding?", "I went to a wedding.", "wedding~1"),
        ("Did we talk about the wedding?", "I went to a wedding.", "wedding~1"),
        ("¿Qué dije de mi ex novio?", "Vi a mi ex-novio.", "novio~1"),
    ],
)
async def test_episode_recall_searches_the_topic_and_original_spelling(
    query, message, indexed_spelling
):
    driver = episode_driver([saved_episode(user_turns=[message])])

    excerpts = await recall_episode_excerpts(driver, query, "owner")

    assert len(excerpts) == 1
    assert message in excerpts[0]
    assert indexed_spelling in driver.execute_query.await_args.kwargs["query"]


def test_query_character_budget_does_not_remove_question_after_long_tokens():
    question = "¿Qué pasó con Ana?"
    req = chat_request(
        messages=[
            ChatMessage(
                role="user", content=("https://example.com/" + "a" * 80 + " ") * 30 + question
            )
        ]
    )
    assert build_search_query(req.messages).endswith(question)


@pytest.mark.parametrize("with_metadata", [False, True])
async def test_episode_recall_does_not_require_partial_graph_metadata(with_metadata):
    graph = SimpleNamespace(
        driver=episode_driver([saved_episode(user_turns=["I felt excluded at the wedding."])]),
        search_=AsyncMock(),
    )
    metadata = (
        CompilationMetadataResponse(
            is_partial=False, total_estimated_tokens=1, included_edge_ids=[], included_node_ids=[]
        )
        if with_metadata
        else None
    )
    request = chat_request(
        compilationMetadata=metadata,
        messages=[ChatMessage(role="user", content="What did I tell you about the wedding?")],
    )
    outcome = await maybe_run_graph_rag(request, graph)
    graph.search_.assert_not_awaited()
    assert outcome.result.has_context
    assert "I felt excluded at the wedding." in request.system_instruction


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
    assert "active memory in case of conflict" in request.system_instruction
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

    driver.execute_query.side_effect = slow_episode_search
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
