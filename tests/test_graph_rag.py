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


def saved_episode(content="", owner="owner", user_turns=None, date="2026-12-03", summary=None):
    return {
        "owner": owner,
        "date": date,
        "summary": summary,
        "legacy_content": content,
        "user_turns": user_turns,
    }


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
    calls = graph.driver.execute_query.await_args_list
    episode_query = next(call.kwargs["query"] for call in calls if "query" in call.kwargs)
    for call in calls:
        assert not {"boda", "familia"}.intersection(call.kwargs.get("terms", []))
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
    span = Mock()
    monkeypatch.setattr("app.services.graph_rag.capture_span", span)
    graph = SimpleNamespace(
        driver=episode_driver(
            [saved_episode("User: I felt invisible to my family at the wedding.")]
        ),
        search_=AsyncMock(
            return_value=SimpleNamespace(edges=[], nodes=[]),
            side_effect=TimeoutError if mode == "timeout" else None,
        ),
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


async def test_slow_episode_reaches_prompt_after_fast_graph_search(monkeypatch):
    capture = Mock()
    monkeypatch.setattr("app.services.graph_rag.capture_span", capture)
    driver = episode_driver()

    async def slow_search(*args, **kwargs):
        await asyncio.sleep(1.6)
        return [saved_episode(user_turns=["My hiking hobby started in Vermont."])], None, None

    driver.execute_query.side_effect = slow_search
    graph = SimpleNamespace(
        driver=driver, search_=AsyncMock(return_value=SimpleNamespace(edges=[], nodes=[]))
    )
    req = chat_request(messages=[ChatMessage(role="user", content="Tell me about my hiking hobby")])
    await maybe_run_graph_rag(req, graph)
    assert "Vermont" in req.system_instruction
    assert capture.call_args.kwargs["properties"]["episode_status"] == "found"


async def test_request_cancellation_stops_episode_query():
    driver = episode_driver()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    driver.execute_query.side_effect = blocked
    graph = SimpleNamespace(
        driver=driver, search_=AsyncMock(return_value=SimpleNamespace(edges=[], nodes=[]))
    )
    task = asyncio.create_task(maybe_run_graph_rag(chat_request(), graph))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()


async def test_driver_timeout_keeps_fast_graph_results(monkeypatch):
    capture = Mock()
    monkeypatch.setattr("app.services.graph_rag.capture_span", capture)
    driver = episode_driver()
    driver.execute_query.side_effect = TimeoutError("driver timeout")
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
    assert capture.call_args.kwargs["properties"]["episode_status"] == "timeout"
    assert outcome.enabled
    assert "hiking" in request.system_instruction


async def test_episode_recall_includes_summary_alongside_excerpt_for_constraints():
    summary = (
        "Se habló del cabello ondulado natural: los geles y espumas han dado resultados "
        "pesados o tiesos, mientras que la crema para peinar de Herbal Essences deja brillo."
    )
    driver = episode_driver(
        [
            saved_episode(
                owner="other",
                summary="Other user dislikes geles y espumas con Herbal Essences.",
                user_turns=["Herbal Essences crema para peinar"],
            ),
            saved_episode(
                date="2026-12-04",
                summary=summary,
                user_turns=[
                    "Me gusta el shampoo y crema para peinar de Herbal Essences de leche de coco.",
                    "Ya he probado también espumas y geles y me dejan el pelo tieso.",
                ],
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(
        driver,
        "La crema para peinar de Herbal Essences de leche de coco me deja el pelo brillante",
        "owner",
    )
    assert len(excerpts) == 1
    assert "Summary:" in excerpts[0]
    assert "geles y espumas han dado resultados pesados o tiesos" in excerpts[0]
    assert "User excerpt:" in excerpts[0]
    assert "Herbal Essences" in excerpts[0]
    assert "Other user" not in excerpts[0]
    assert driver.execute_query.await_args.kwargs["max_summary_chars"] == 650


async def test_episode_recall_collapses_duplicate_episodes_with_different_summaries():
    driver = episode_driver(
        [
            saved_episode(
                date="2026-12-04",
                summary="Resumen A: los geles y espumas dejan el pelo pastoso.",
                user_turns=["La crema para peinar de Herbal Essences me deja el pelo brillante."],
            ),
            saved_episode(
                date="2026-12-04",
                summary="Resumen B: la usuaria prefiere Herbal Essences sobre geles.",
                user_turns=["La crema para peinar de Herbal Essences me deja el pelo brillante."],
            ),
            saved_episode(
                date="2026-12-07",
                summary="Moroccanoil Glimmer Shine es un spray libre de alcohol para pelo brillante.",
                user_turns=["Busco un spray para el pelo brillante que ayude con el frizz."],
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(
        driver, "crema para peinar Herbal Essences pelo brillante", "owner"
    )
    assert len(excerpts) == 2
    assert sum("Herbal Essences" in item for item in excerpts) == 1
    assert any("Moroccanoil" in item for item in excerpts)


async def test_typed_episode_requires_user_turn_hit_not_summary_only():
    driver = episode_driver(
        [
            saved_episode(
                date="2026-12-04",
                summary="Se recomendaron geles y mousses para definir rizos.",
                user_turns=["¿Qué crema hidratante recomiendas para piel seca?"],
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(driver, "geles y mousses para definir rizos", "owner")
    assert excerpts == []


async def test_episode_recall_uses_summary_for_legacy_multiturn_episode_and_bounds_text():
    long_summary = "Cabello ondulado: geles y espumas dejan el pelo pastoso y tieso.\n\n" + (
        "detalle adicional " * 60
    )
    driver = episode_driver(
        [
            saved_episode(
                content="User: Tengo piel seca.\n\nAssistant: Ok.\n\nUser: Unattributed turn.",
                date="2026-11-20",
                summary=long_summary,
            ),
            saved_episode(
                content="User: Tengo piel seca.\n\nAssistant: Ok.\n\nUser: Geles y espumas.",
                date="2026-11-19",
                summary=None,
            ),
        ]
    )
    excerpts = await recall_episode_excerpts(driver, "geles y espumas para pelo ondulado", "owner")
    assert len(excerpts) == 1
    assert "[Conversation 2026-11-20] Summary:" in excerpts[0]
    assert "geles y espumas dejan el pelo pastoso y tieso." in excerpts[0]
    assert "Unattributed turn" not in excerpts[0]
    assert "\n" not in excerpts[0]
    assert len(excerpts[0]) <= 700


async def test_chronology_distinguishes_end_clearance_and_later_event(monkeypatch):
    capture = Mock()
    monkeypatch.setattr("app.services.graph_rag.capture_span", capture)
    graph = SimpleNamespace(
        driver=episode_driver(), search_=AsyncMock(return_value=SimpleNamespace(edges=[], nodes=[]))
    )
    request = chat_request(
        compilation="""Tratamiento y recuperación
- [episodio 2026-12-09] Dejó el tratamiento. [desde 2026-08-12]
- [registro 2026-08-25] El tratamiento abandonó el cuerpo el 21 de agosto. [desde 2026-08-21]
Cirugía
- [episodio 2026-12-11] La cirugía tuvo lugar el 2 de septiembre. [desde 2026-09-02]
""",
        messages=[
            ChatMessage(role="user", content="Mi recuperación sigue lenta después de la cirugía")
        ],
    )
    await maybe_run_graph_rag(request, graph)
    for date in ("2026-08-12", "2026-08-21", "2026-09-02"):
        assert date in request.system_instruction
    stats = capture.call_args.kwargs["properties"]
    assert stats["episode_status"] == "empty"
    assert stats["focused_records"] == 3


async def test_progress_survives_dedup_and_rejects_expired_hit():
    graph = SimpleNamespace(
        driver=episode_driver(),
        search_=AsyncMock(
            return_value=SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid="known-edge",
                        fact="La evolución de la escritura es lenta pero constante.",
                        valid_at=None,
                    ),
                    SimpleNamespace(uuid="obsolete", fact="Escritura obsoleta", expired_at=True),
                ],
                nodes=[],
            )
        ),
    )
    request = chat_request(
        messages=[
            ChatMessage(role="user", content="¿Cómo va mi escritura después de tantos meses?")
        ]
    )
    await maybe_run_graph_rag(request, graph)
    assert "lenta pero constante" in request.system_instruction
    assert "obsoleta" not in request.system_instruction


def test_longitudinal_question_retains_middle_and_previous_user_anchor():
    messages = [
        ChatMessage(role="user", content="Mi rehabilitación sigue pendiente"),
        ChatMessage(role="assistant", content="Especulación"),
        ChatMessage(
            role="user",
            content="durante meses "
            + "primero " * 65
            + "escritura "
            + "tercero " * 65
            + "¿cómo sigo?",
        ),
    ]
    query = build_search_query(messages)
    assert "rehabilitación" in query and "escritura" in query
    assert "Especulación" not in query and len(query.split()) <= 96


async def test_same_excerpt_does_not_attach_history_from_a_different_episode():
    fresh = saved_episode(user_turns=["Acme trabajo contrato"], date="2026-12-01")
    older = {
        **fresh,
        "date": "2026-10-01",
        "periods": [{"fact": "Acme trabajo anterior", "start": "2026-01-01", "end": "2026-03-02"}],
    }
    for rows in ([fresh, older], [older, fresh]):
        excerpts = await recall_episode_excerpts(
            episode_driver(rows), "Acme trabajo contrato", "owner"
        )
        assert len(excerpts) == 1
        assert "2026-12-01" in excerpts[0] and "anterior" not in excerpts[0]


async def test_episode_failure_is_distinguishable_from_empty_results(monkeypatch):
    capture = Mock()
    monkeypatch.setattr("app.services.graph_rag.capture_span", capture)
    driver = episode_driver()
    driver.execute_query.side_effect = RuntimeError("unavailable")
    graph = SimpleNamespace(
        driver=driver, search_=AsyncMock(return_value=SimpleNamespace(edges=[], nodes=[]))
    )
    await maybe_run_graph_rag(chat_request(), graph)
    props = capture.call_args.kwargs["properties"]
    assert props["episode_status"] == "error" and props["episode_ms"] >= 0


async def test_closed_metadata_cannot_outrank_current_employment():
    req = chat_request(
        compilation="""Trabajo
- [registro 2026-12-01] Dejó Acme y ahora trabaja en Zenit [desde 2026-11-28]
- [registro 2026-12-02] Trabajó en Globex [desde 2020-01-01] [hasta 2022-05-01]""",
        messages=[
            ChatMessage(role="user", content="¿Cómo ha cambiado mi trabajo durante estos meses?")
        ],
    )
    await maybe_run_graph_rag(
        req,
        SimpleNamespace(
            driver=episode_driver(),
            search_=AsyncMock(return_value=SimpleNamespace(edges=[], nodes=[])),
        ),
    )
    assert "Zenit" in req.system_instruction and "Globex" not in req.system_instruction


def test_previous_anchors_cannot_trigger_episode_recall():
    messages = [
        ChatMessage(role="user", content="Rehabilitación deportiva"),
        ChatMessage(role="user", content="¿Cómo va mi escritura durante todos estos meses?"),
    ]
    assert "rehabilitación" not in build_search_query(messages, include_recent_context=False)


async def test_semantic_rank_and_future_validity_survive_lexical_noise():
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)

    def edge(i, fact, end=None, expired=None):
        return SimpleNamespace(
            uuid=str(i), name="FACT", fact=fact, valid_at=None, invalid_at=end, expired_at=expired
        )

    results = SimpleNamespace(
        edges=[
            edge(0, "expired record", now - timedelta(days=1)),
            edge(1, "semantic winner", now + timedelta(days=1), now),
            edge(21, "superseded record", expired=now),
        ]
        + [edge(i, "necesito") for i in range(2, 20)],
        nodes=[SimpleNamespace(uuid="first", name="semantic node", summary="example")]
        + [SimpleNamespace(uuid=str(i), name="hablar", summary="necesito") for i in range(20)],
    )
    req = chat_request(
        messages=[
            ChatMessage(
                role="user", content="Necesito hablar sobre trabajo problemas personales familiares"
            )
        ]
    )
    await maybe_run_graph_rag(
        req, SimpleNamespace(driver=episode_driver(), search_=AsyncMock(return_value=results))
    )
    assert "semantic winner" in req.system_instruction and "semantic node" in req.system_instruction
    assert "expired record" not in req.system_instruction
    assert "superseded record" not in req.system_instruction
    assert f"[until: {now + timedelta(days=1):%Y-%m-%d}]" in req.system_instruction


@pytest.mark.parametrize("mode", ["casual", "complete", "missing", "temporal"])
async def test_focus_gates_and_preserves_the_compiled_source_date(mode):
    fact = "La evolución de mi escritura favorita ha sido constante."
    line = "- [episodio 2026-12-09] " + fact + " [desde 2026-11-29T10:01:00]"
    req = chat_request(
        compilation=line,
        messages=[
            ChatMessage(
                role="user",
                content="mi escritura ha sido constante"
                if mode != "casual"
                else "Quiero hablar de mi escritura favorita",
            )
        ],
    )
    if mode == "complete":
        req.compilationMetadata.is_partial = False
    if mode == "missing":
        req.compilationMetadata = None
    hit = SimpleNamespace(uuid="known-edge", fact=fact, valid_at=None)
    graph = SimpleNamespace(
        driver=episode_driver(),
        search_=AsyncMock(return_value=SimpleNamespace(edges=[hit], nodes=[])),
    )
    result = await maybe_run_graph_rag(req, graph)
    if mode == "temporal":
        assert line in req.system_instruction and req.system_instruction.count(fact) == 1
    else:
        assert req.system_instruction == "Be kind"
        if mode != "casual":
            assert not result.enabled and result.skip_reason


async def test_continuity_reaches_system_prompt_even_if_graph_search_fails(monkeypatch):
    graph = SimpleNamespace(driver=episode_driver(), search_=AsyncMock(side_effect=TimeoutError()))
    remembered = "Earlier progress: gradually resumed painting."
    continuity = AsyncMock(return_value=remembered)
    monkeypatch.setattr("app.services.graph_rag.recall_continuity", continuity)
    request = chat_request(
        messages=[
            ChatMessage(role="user", content="I used to paint every evening."),
            ChatMessage(role="assistant", content="Some unrelated assistant speculation."),
            ChatMessage(role="user", content="I painted a landscape today."),
        ]
    )
    outcome = await maybe_run_graph_rag(request, graph)
    assert outcome.enabled
    assert remembered in request.system_instruction
    assert continuity.await_args.args[2:4] == (
        "I painted a landscape today.",
        "I used to paint every evening.",
    )
    assert "speculation" not in request.system_instruction
