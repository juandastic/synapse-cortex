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


async def test_recall_keeps_updates_and_historical_facts_with_real_cypher(monkeypatch):
    monkeypatch.setattr("app.services.episode_recall.EPISODE_SEARCH_TIMEOUT_SECONDS", 5.0)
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
