"""Opt-in Cypher regression coverage against a disposable local Neo4j."""

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from graphiti_core.driver.driver import GraphProvider
from neo4j import AsyncGraphDatabase

from app.services.episode_recall import recall_episode_excerpts

_PORT = os.getenv("TEST_EPISODE_RECALL_NEO4J_PORT")
pytestmark = pytest.mark.skipif(not _PORT, reason="requires a disposable local Neo4j")


@pytest.fixture
def no_external_network():
    """This module connects only to the explicitly configured loopback database."""


async def test_recall_keeps_updates_and_historical_facts_with_real_cypher():
    owner = uuid4().hex
    now = datetime.now(UTC)
    old_date = now - timedelta(days=10)
    new_date = now - timedelta(days=2)
    future_date = now + timedelta(days=30)

    old_text = "Vivo en Bogotá y el trancón me agota."
    new_text = "Me mudé a Medellín y me sentí muy sola durante la mudanza."
    past_text = "Trabajé en Acme hasta 2020 y la despedida fue humillante."
    future_text = "Mi contrato con Zenit termina en junio y me angustia."
    legacy_text = (
        "User: Tengo piel seca.\n\nAssistant: Entendido.\n\n"
        "User: Los geles y espumas me dejan el pelo pastoso."
    )
    legacy_summary = "Pelo ondulado: los geles y espumas dejan el pelo pastoso y tieso."
    episodes = [
        ["old", old_date, old_text, [old_text], ["bogota"], "Vivía en Bogotá con trancón."],
        ["new", new_date, new_text, [new_text], ["medellin", "bogota"], "Se mudó a Medellín."],
        ["past", new_date, past_text, [past_text], ["acme"], None],
        ["future", new_date, future_text, [future_text], ["zenit"], None],
        ["legacy", new_date, legacy_text, None, [], legacy_summary],
    ]
    relations = [
        ["bogota", "old", new_date, new_date],
        ["medellin", "new", None, None],
        ["acme", "past", old_date, new_date],
        ["zenit", "future", future_date, new_date],
    ]
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{int(_PORT)}") as neo:
        await neo.execute_query(
            """
            CREATE FULLTEXT INDEX episode_content IF NOT EXISTS FOR (e:Episodic)
            ON EACH [e.content, e.source, e.source_description, e.group_id]
            """
        )
        await neo.execute_query("CALL db.awaitIndex('episode_content', 30)")
        driver = SimpleNamespace(
            provider=GraphProvider.NEO4J, fulltext_syntax="", execute_query=neo.execute_query
        )
        try:
            await neo.execute_query(
                """
                UNWIND $episodes AS episode
                CREATE (:Episodic {uuid: $owner + episode[0], group_id: $owner,
                    source: 'message', content: episode[2], recall_user_turns: episode[3],
                    summary: episode[5],
                    valid_at: episode[1], created_at: episode[1],
                    entity_edges: [edge IN episode[4] | $owner + edge]})
                """,
                owner=owner,
                episodes=episodes,
            )
            await neo.execute_query(
                """
                UNWIND $relations AS edge
                CREATE (:Entity {group_id: $owner})-[:RELATES_TO {uuid: $owner + edge[0],
                    created_at: $now, valid_at: $start, fact: 'Acme y la despedida',
                    group_id: $owner, episodes: [$owner + edge[1]], invalid_at: edge[2],
                    expired_at: edge[3]}]->(:Entity {group_id: $owner})
                """,
                owner=owner,
                relations=relations,
                now=new_date,
                start=old_date - timedelta(days=100),
            )

            assert not await recall_episode_excerpts(driver, "Bogotá y el trancón", owner)
            for query, expected in [
                ("Medellín y la mudanza", new_text),
                ("Medellín y la mudanza", "Se mudó a Medellín."),
                ("Acme y la despedida", past_text),
                ("Contrato con Zenit", future_text),
                ("geles y espumas pelo pastoso", legacy_summary),
            ]:
                excerpts = await recall_episode_excerpts(driver, query, owner)
                assert len(excerpts) == 1
                assert expected in excerpts[0]
                assert ("Closed historical interval" in excerpts[0]) == ("Acme" in query)
            await neo.execute_query(
                "MATCH (e:Episodic {uuid:$id}) REMOVE e.valid_at", id=owner + "past"
            )
            assert (
                "Closed historical interval"
                in (await recall_episode_excerpts(driver, "Acme despedida", owner))[0]
            )
            await neo.execute_query(
                """CREATE (:Episodic {uuid:$id,group_id:$owner,source:'message',created_at:$now,
                  valid_at:$now,entity_edges:[$owner+'acme'],content:'mere repetition'})""",
                id=owner + "later",
                owner=owner,
                now=now,
            )
            assert (
                "Closed historical interval"
                in (await recall_episode_excerpts(driver, "Acme despedida", owner))[0]
            )
            await neo.execute_query(
                "MATCH ()-[h:RELATES_TO {uuid:$id}]->() SET h.expired_at=localdatetime({datetime:$now})",
                id=owner + "acme",
                now=now,
            )
            assert not await recall_episode_excerpts(driver, "Acme despedida", owner)
            await neo.execute_query(
                "MATCH (e:Episodic {uuid:$id}) SET e.recall_closed_edges=[$edge]",
                id=owner + "past",
                edge=owner + "acme",
            )
            assert (
                "Closed historical interval"
                in (await recall_episode_excerpts(driver, "Acme despedida", owner))[0]
            )
            await neo.execute_query(
                "MATCH ()-[h:RELATES_TO {uuid:$id}]->() REMOVE h.created_at", id=owner + "acme"
            )
            result = await recall_episode_excerpts(driver, "Acme despedida", owner)
            assert not result
            await neo.execute_query(
                "MATCH ()-[h:RELATES_TO {uuid:$id}]->() SET h.created_at=$date",
                id=owner + "acme",
                date=new_date,
            )
            await neo.execute_query(
                """
                CREATE (:Episodic {group_id:$owner,source:'text',name:'user_memory_correction',
                created_at:$now,content:'correction'})""",
                owner=owner,
                now=now,
            )
            assert not await recall_episode_excerpts(driver, "Acme y la despedida", owner)
        finally:
            await neo.execute_query("MATCH (n {group_id: $owner}) DETACH DELETE n", owner=owner)


async def test_semantic_recall_is_scoped_idempotent_and_respects_revocations():
    from unittest.mock import AsyncMock

    from app.services.continuity import CANDIDATES, index_episode, recall_continuity

    owner = uuid4().hex
    other = uuid4().hex
    now = datetime.now(UTC)
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{int(_PORT)}") as neo:
        driver = SimpleNamespace(execute_query=neo.execute_query)
        graph = SimpleNamespace(
            driver=driver, embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0, 0.0]))
        )
        try:
            await neo.execute_query(
                """
            UNWIND [$owner,$other] AS user
            CREATE (e:Episodic {group_id:user,source:'message',uuid:user,summary:user,created_at:$now,entity_edges:[user]})
            CREATE (:Entity {group_id:user})-[:RELATES_TO {group_id:user,uuid:user,episodes:[user],fact_embedding:[1.0,0.0],fact:'active '+user,created_at:$now}]->(:Entity {group_id:user})
            """,
                owner=owner,
                other=other,
                now=now,
            )
            for u in (owner, other):
                data, _, _ = await neo.execute_query(CANDIDATES, user=u, ids=[owner, other])
                assert [r["id"] for r in data] == [u]
                assert await index_episode(graph, u, u, u, None, apply=False)
                assert await index_episode(graph, u, u, u, None, apply=True)
                assert not await index_episode(graph, u, u, u, None, apply=True)

            async def recall():
                stats = {}
                out = await recall_continuity(graph, owner, "planes de carrera", "", stats)
                assert "continuity_error" not in stats
                return out

            before = await recall()
            assert owner in before and other not in before and "digest" in before
            await neo.execute_query(
                """CREATE (:Episodic {group_id:$owner,source:'text',name:'user_memory_correction',created_at:$date})""",
                owner=owner,
                date=now + timedelta(hours=1),
            )
            after = await recall()
            assert "digest" not in after and "active " + owner in after
            await neo.execute_query(
                "MATCH ()-[r:RELATES_TO {uuid:$owner}]->() SET r.expired_at=$now",
                owner=owner,
                now=now,
            )
            assert not await recall()
        finally:
            await neo.execute_query(
                "MATCH (n) WHERE n.group_id IN [$owner,$other] DETACH DELETE n",
                owner=owner,
                other=other,
            )


async def test_timeline_doc_never_crosses_owner_or_correction():
    from app.services.case_recall import recall_case

    owner = uuid4().hex
    other = uuid4().hex
    now = datetime.now(UTC)
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{int(_PORT)}") as neo:
        try:
            await neo.execute_query(
                """UNWIND [$owner,$other] AS u
            CREATE (:Episodic {group_id:u,uuid:u,source:'message',created_at:$now,summary:'Andrea volvió de viaje', attachment_evidence:['Informe '+u]})""",
                owner=owner,
                other=other,
                now=now,
            )

            async def lookup():
                return await recall_case(neo, owner, ["¿Qué pasó con Andrea?"], "andrea", {})

            text = await lookup()
            assert owner in text and other not in text
            await neo.execute_query(
                """CREATE (:Episodic {group_id:$owner,source:'text',name:'user_memory_correction',created_at:$now})""",
                owner=owner,
                now=now + timedelta(seconds=2),
            )
            assert not await lookup()
        finally:
            await neo.execute_query(
                "MATCH (e:Episodic) WHERE e.group_id IN [$owner,$other] DETACH DELETE e",
                owner=owner,
                other=other,
            )


async def test_backfill_scope_preview_and_idempotence():
    from unittest.mock import AsyncMock

    from app.scripts.backfill_evidence import backfill

    owner = uuid4().hex
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{_PORT}", auth=None) as neo:
        graph = SimpleNamespace(
            driver=neo, embedder=SimpleNamespace(create=AsyncMock(return_value=[0.1, 0.2]))
        )
        item = dict(owner=owner, name="session_a", id=owner, documents=["Informe 123456789"])
        try:
            await neo.execute_query(
                "CREATE (:Episodic {group_id:$owner,name:'session_a',uuid:$owner,source:'message',created_at:datetime()})",
                owner=owner,
            )
            assert await backfill(graph, owner, item) == "eligible"
            assert await backfill(graph, "other", item, True) == "mismatch"
            assert await backfill(graph, owner, {**item, "name": "session_b"}, True) == "skipped"
            graph.embedder.create.assert_not_called()
            assert await backfill(graph, owner, item, True) == "updated"
            assert await backfill(graph, owner, item, True) == "skipped"
            graph.embedder.create.assert_awaited_once_with("Informe [redacted]")
        finally:
            await neo.execute_query(
                "MATCH (e:Episodic {group_id:$owner}) DETACH DELETE e", owner=owner
            )


async def test_existing_index_gets_missing_document_and_matches_accents():
    from unittest.mock import AsyncMock

    from app.scripts.backfill_evidence import backfill
    from app.services.case_recall import recall_case

    owner = uuid4().hex
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{_PORT}", auth=None) as neo:
        graph = SimpleNamespace(
            driver=neo, embedder=SimpleNamespace(create=AsyncMock(return_value=[0.5, 0.6]))
        )
        item = dict(owner=owner, name="session_a", id=owner, documents=["TOMOGRAFIA ILEITIS"])
        try:
            await neo.execute_query(
                """CREATE (:Episodic {group_id:$owner,name:'session_a',uuid:$owner,source:'message',created_at:datetime(),summary:'María fue al hospital',continuity_v1:[0.3,0.4],recall_user_turns:['Viaje anterior'],continuity_quotes:['Viaje anterior'],continuity_kinds:['experience']})
            CREATE (:Entity {group_id:$owner,name:'María'})""",
                owner=owner,
            )
            assert await backfill(graph, owner, dict(item, documents=[]), True) == "skipped"
            assert await backfill(graph, owner, item, True) == "updated"
            assert await backfill(graph, owner, item, True) == "skipped"
            graph.embedder.create.assert_awaited_once_with(
                "Viaje anterior\nMaría fue al hospital\nTOMOGRAFIA ILEITIS"
            )
            for query in (
                "Informe de Maria",
                "Maria tiene dudas",
                "¿Recuerdas la tomografía por ileítis?",
            ):
                assert "TOMOGRAFIA" in await recall_case(neo, owner, [query], None, {})
        finally:
            await neo.execute_query("MATCH (n {group_id:$owner}) DETACH DELETE n", owner=owner)


async def test_previous_session_correction_and_retired_chunk(monkeypatch):
    from app.schemas.models import ChatCompletionRequest
    from app.services.previous_session import verified_previous_session

    owner = uuid4().hex
    now = datetime.now(UTC)
    request = ChatCompletionRequest(
        user_id=owner,
        session_id="active",
        messages=[],
        previous_session={
            "session_id": "before",
            "exchanges": [
                {
                    "at_ms": int((now - timedelta(hours=4)).timestamp() * 1000),
                    "user": "Old",
                    "assistant": "Question?",
                }
            ],
        },
    )
    monkeypatch.setattr(
        "app.services.previous_session.render_previous_session", lambda _: "accepted"
    )
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{_PORT}", auth=None) as neo:
        graph = SimpleNamespace(driver=neo)
        try:
            assert not await verified_previous_session(request, graph)
            request.previous_session.pending_ingest = True
            assert await verified_previous_session(request, graph) == "accepted"
            request.previous_session.pending_ingest = False
            await neo.execute_query(
                """CREATE (:Episodic {group_id:$u,name:'session_before_part_1',source:'message',valid_at:datetime(),uuid:'a'}),
            (:Episodic {group_id:$u,name:'session_before_part_2',source:'message',valid_at:datetime(),uuid:'b',entity_edges:[$edge]})""",
                u=owner,
                edge=owner,
            )
            assert await verified_previous_session(request, graph) == "accepted"
            await neo.execute_query(
                """CREATE (:Entity {group_id:$u})-[:RELATES_TO {group_id:$u, uuid:$u,episodes:['b'],expired_at:datetime()}]->(:Entity {group_id:$u})""",
                u=owner,
            )
            assert not await verified_previous_session(request, graph)
            # A historical relationship mentioned again does not revoke the new exchange.
            await neo.execute_query(
                """MATCH ()-[r:RELATES_TO {group_id:$u}]->()
                SET r.created_at=datetime()-duration('P8D'),
                    r.expired_at=datetime()-duration('P6D'),
                    r.invalid_at=datetime()-duration('P7D')""",
                u=owner,
            )
            assert await verified_previous_session(request, graph) == "accepted"
            # A later correction effective before the conversation still blocks it.
            await neo.execute_query(
                "MATCH ()-[r:RELATES_TO {group_id:$u}]->() SET r.expired_at=datetime()", u=owner
            )
            assert not await verified_previous_session(request, graph)
            await neo.execute_query("MATCH (n:Entity {group_id:$u}) DETACH DELETE n", u=owner)
            assert await verified_previous_session(request, graph) == "accepted"
            await neo.execute_query(
                """CREATE (:Episodic {group_id:$u,name:'notion_correction',source:'text',created_at:datetime()-duration('PT1H')})""",
                u=owner,
            )
            assert not await verified_previous_session(request, graph)
        finally:
            await neo.execute_query("MATCH (n {group_id:$u}) DETACH DELETE n", u=owner)


@pytest.mark.parametrize("change", ["deleted", "other_owner", "retired", "corrected", "during"])
async def test_session_recall_and_published_brief_require_every_source(change):
    from unittest.mock import AsyncMock

    from app.services.continuity import recall_continuity
    from app.services.hydration_compiler import HydrationCompiler
    from app.services.hydration_store import HydrationStore
    from app.services.persisted_hydration import PersistedHydration
    from app.services.session_synthesis import Contribution, Synthesis, store_synthesis

    owner, other = uuid4().hex, uuid4().hex
    start = int((datetime.now(UTC) - timedelta(days=2)).timestamp() * 1000)
    parts = [owner + "1", owner + "2"]
    synthesis = Synthesis(
        brief="Hipótesis del vivero por comprobar.",
        reasoning="El usuario descartó el sol. El asistente propuso investigar el cortavientos.",
        contributions=[
            Contribution(
                turn=4, summary="Humedad provisional.", quote="Posible efecto de la humedad."
            )
        ],
    )
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{int(_PORT)}") as neo:
        graph = SimpleNamespace(
            driver=neo, embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0, 0.0]))
        )
        store = HydrationStore(neo)
        try:
            await neo.execute_query(
                """
                UNWIND $parts AS id
                CREATE (:Episodic {uuid:id,group_id:$owner,source:'message',
                    valid_at:datetime()-duration('P1D'),created_at:datetime()-duration('P1D'),entity_edges:[]})
                """,
                parts=parts,
                owner=owner,
            )
            assert not await store_synthesis(graph, other, parts, synthesis, start=start)
            assert not await store_synthesis(
                graph, owner, ["missing", parts[-1]], synthesis, start=start
            )
            assert await store_synthesis(graph, owner, parts, synthesis, start=start)
            assert not await store_synthesis(graph, owner, parts, synthesis, start=start)
            assert not await store.syntheses(other)
            service = PersistedHydration(store, HydrationCompiler(None))
            await store.request(owner)
            assert await service.run_one(owner)
            result = await store.read(owner)
            assert result and synthesis.brief in result.compilation_text
            assert result.metadata.included_episode_ids == parts
            assert synthesis.reasoning not in result.compilation_text
            assert "humedad" not in result.compilation_text
            revision = result.metadata.compilation_revision
            assert await store.chat_read(owner, revision) == ("unchanged", None)
            assert not await recall_continuity(graph, other, "mi casa verde", "", {})
            assert synthesis.reasoning in await recall_continuity(
                graph, owner, "mi casa verde", "", {}
            )
            graph.embedder = None
            assert not await recall_continuity(graph, owner, "otras cosas distintas", "", {})
            out = await recall_continuity(graph, owner, "cortavientos", "", {})
            assert synthesis.reasoning in out and "assistant excerpts" in out and "#4" in out
            query = {
                "during": """CREATE (:Episodic {group_id:$owner,source:'text',
                    name:'notion_correction',created_at:datetime()-duration('PT36H')})""",
                "deleted": "MATCH (p:Episodic {uuid:$part}) DELETE p",
                "other_owner": "MATCH (p:Episodic {uuid:$part}) SET p.group_id=$other",
                "retired": """MATCH (p:Episodic {uuid:$part}) SET p.entity_edges=[$part]
                   CREATE (:Entity {group_id:$owner})-[:RELATES_TO {uuid:$part,
                     group_id:$owner,episodes:[$part],expired_at:datetime()}]->(:Entity {group_id:$owner})""",
                "corrected": """CREATE (:Episodic {group_id:$owner,source:'text',
                    name:'user_memory_correction',created_at:datetime()})""",
            }[change]
            await neo.execute_query(query, part=parts[0], owner=owner, other=other)
            assert not await recall_continuity(graph, owner, "cortavientos", "", {})
            assert not await store.syntheses(owner)
            assert await store.chat_read(owner, revision) == ("revoked", None)
            assert not await store.read(owner)
        finally:
            await neo.execute_query(
                "MATCH (n) WHERE n.group_id IN [$owner,$other] OR n.user_id=$owner DETACH DELETE n",
                owner=owner,
                other=other,
            )


async def test_session_generic_long_word_cannot_surface_private_reasoning():
    from unittest.mock import AsyncMock

    from app.services.continuity import recall_continuity
    from app.services.session_synthesis import Synthesis, store_synthesis

    user = uuid4().hex
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{int(_PORT)}") as neo:
        try:
            await neo.execute_query(
                "CREATE (:Episodic {uuid:$user,group_id:$user,source:'message',valid_at:datetime()})",
                user=user,
            )
            graph = SimpleNamespace(
                driver=neo, embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0, 0.0]))
            )
            syn = Synthesis(
                brief="Vivero",
                reasoning="Hay pendientes y explicaciones sobre el cortavientos del vivero.",
                contributions=[],
            )
            assert await store_synthesis(graph, user, [user], syn, start=1)
            graph.embedder.create.return_value = [0.52, 0.854]
            for q in [
                "¿Cómo hago para organizar mis pendientes de mañana?",
                "Dame explicaciones sobre fracciones",
            ]:
                stats = {}
                assert not await recall_continuity(graph, user, q, "", stats)
                assert not stats.get("continuity_error")
            assert syn.reasoning in await recall_continuity(
                graph, user, "vivero y cortavientos", "", {}
            )
            assert syn.reasoning in await recall_continuity(graph, user, "cortavientos", "", {})
        finally:
            await neo.execute_query("MATCH (e:Episodic {group_id:$user}) DELETE e", user=user)


@pytest.mark.parametrize("indexed_turns", [False, True])
async def test_retry_finishes_missing_episode_evidence_without_reextracting_graph(indexed_turns):
    from unittest.mock import AsyncMock

    from app.schemas.models import IngestRequest
    from app.services.ingestion import IngestionService
    from app.services.job_store import create_job, get_job, remove_job

    user, session, job = uuid4().hex, uuid4().hex, uuid4().hex
    req = IngestRequest(
        userId=user,
        sessionId=session,
        jobId=job,
        messages=[dict(role="user", content="El viento cambió.", timestamp=1)],
        metadata=dict(sessionStartedAt=1, sessionEndedAt=2, messageCount=1),
    )
    async with AsyncGraphDatabase.driver(f"bolt://127.0.0.1:{int(_PORT)}") as neo:
        try:
            await neo.execute_query(
                """CREATE (:Episodic {uuid:$user,group_id:$user,name:$name,
                source:'message',content:'User: El viento cambió.',valid_at:datetime(),
                recall_user_turns:$turns,summary:$summary,attachment_evidence:['Documento original']})""",
                user=user,
                name="session_" + session,
                turns=["El viento cambió."] if indexed_turns else None,
                summary="Resumen previo" if indexed_turns else None,
            )
            llm = SimpleNamespace(
                generate_response=AsyncMock(return_value=dict(summary="Resumen nuevo", items=[]))
            )
            graph = SimpleNamespace(
                driver=neo,
                llm_client=llm,
                add_episode=AsyncMock(),
                embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0, 0.0])),
            )
            service = IngestionService(graph, "test")
            create_job(job, user, session)
            await service._process_background(job, req)
            assert get_job(job).status == "completed"
            rows, _, _ = await neo.execute_query(
                """MATCH (e:Episodic {group_id:$user})
            RETURN e.summary AS s,e.recall_user_turns AS t,e.continuity_v1 AS v,e.attachment_evidence AS docs""",
                user=user,
            )
            assert len(rows) == 1 and rows[0]["v"] == [1.0, 0.0]
            assert rows[0]["t"] == ["El viento cambió."] and rows[0]["docs"] == [
                "Documento original"
            ]
            assert rows[0]["s"] == ("Resumen previo" if indexed_turns else "Resumen nuevo")
            await service._process_background(job, req)
            graph.add_episode.assert_not_awaited()
            graph.embedder.create.assert_awaited_once()
        finally:
            remove_job(job)
            await neo.execute_query("MATCH (e:Episodic {group_id:$user}) DELETE e", user=user)
