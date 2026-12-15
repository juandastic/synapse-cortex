import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.schemas.models import IngestMessage, IngestMetadata, IngestRequest
from app.services.ingestion import IngestionService
from app.services.job_store import create_job, get_job, remove_job


@pytest.fixture
def ingest_request():
    job_id = f"test-{uuid4()}"
    ingest_request = IngestRequest(
        jobId=job_id,
        userId="owner",
        sessionId="session",
        messages=[{"role": "user", "content": "I live in Bogota", "timestamp": 1000}],
        metadata={"sessionStartedAt": 1000, "sessionEndedAt": 2000, "messageCount": 1},
    )
    yield ingest_request
    remove_job(job_id)


async def test_duplicate_ingest_starts_only_one_background_job(ingest_request):
    service = IngestionService(SimpleNamespace(), "test-model")
    service._process_background = AsyncMock()
    first = await service.accept_session(ingest_request)
    second = await service.accept_session(ingest_request)
    await asyncio.sleep(0)
    assert first.status == second.status == "processing"
    service._process_background.assert_awaited_once_with(ingest_request.jobId, ingest_request)
    assert get_job(ingest_request.jobId).user_id == "owner"


@pytest.mark.parametrize("contents", [[], ["1234"]])
async def test_insufficient_sessions_do_not_create_jobs(ingest_request, contents):
    ingest_request.messages = [
        ingest_request.messages[0].model_copy(update={"content": content}) for content in contents
    ]
    service = IngestionService(SimpleNamespace(), "test-model")
    service._process_background = AsyncMock()
    response = await service.accept_session(ingest_request)
    assert response.status == "skipped"
    assert get_job(ingest_request.jobId) is None
    service._process_background.assert_not_awaited()


async def test_episode_preserves_user_details_and_limits_assistant_noise(ingest_request):
    long_user = "My personal details " * 30
    ingest_request.messages[0].content = long_user
    ingest_request.messages.append(
        ingest_request.messages[0].model_copy(
            update={"role": "assistant", "content": "verbose " * 100}
        )
    )
    graph = SimpleNamespace(
        add_episode=AsyncMock(
            return_value=SimpleNamespace(
                nodes=[object()],
                edges=[
                    SimpleNamespace(
                        uuid="past", expired_at=True, invalid_at=True, episodes=["episode"]
                    ),
                    SimpleNamespace(
                        uuid="old", expired_at=True, invalid_at=True, episodes=["other"]
                    ),
                ],
                episode=SimpleNamespace(uuid="episode"),
            )
        )
    )
    service = IngestionService(graph, "test-model")
    service._summarize_episode = AsyncMock(return_value=None)
    service._store_episode_evidence = AsyncMock()
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)
    args = graph.add_episode.await_args.kwargs
    assert args["group_id"] == "owner"
    guidance = args["custom_extraction_instructions"]
    assert "events the User describes" in guidance
    assert "durable preference, dislike, avoidance, or adverse reaction" in guidance
    assert "Do not turn suggestions or interpretations by Assistant into facts" in guidance
    assert "only if the user explicitly supplied it" in guidance
    assert "Returning no relations is valid" in guidance
    assert long_user in args["episode_body"]
    assert "verbose " * 100 not in args["episode_body"]
    assert args["episode_body"].endswith("...")
    service._store_episode_evidence.assert_awaited_once_with(
        "episode", "owner", None, [long_user.strip()], ["past"], []
    )
    job = get_job(ingest_request.jobId)
    assert job.status == "completed"
    assert job.nodes_extracted == 1
    assert job.edges_extracted == 2
    assert job.episode_id == "episode"


async def test_background_failure_is_pollable_instead_of_leaving_job_processing(ingest_request):
    service = IngestionService(
        SimpleNamespace(add_episode=AsyncMock(side_effect=RuntimeError("graph offline"))),
        "test-model",
    )
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)
    job = get_job(ingest_request.jobId)
    assert job.status == "failed"
    assert "graph offline" in job.error


async def test_summary_timeout_still_enqueues_and_completes_committed_ingestion(
    ingest_request, monkeypatch
):
    monkeypatch.setattr("app.services.ingestion.SUMMARY_TIMEOUT_SECONDS", 0.01)
    graph = SimpleNamespace(
        add_episode=AsyncMock(
            return_value=SimpleNamespace(
                nodes=[],
                edges=[],
                episode=SimpleNamespace(uuid="episode"),
            )
        )
    )
    changed = AsyncMock()
    service = IngestionService(graph, "test-model", changed)

    async def stalled_summary(_):
        await asyncio.Event().wait()

    service._summarize_episode = stalled_summary
    service._store_episode_evidence = AsyncMock()
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)
    assert get_job(ingest_request.jobId).status == "completed"
    service._store_episode_evidence.assert_awaited_once_with(
        "episode", "owner", None, ["I live in Bogota"], [], []
    )
    changed.assert_awaited_once_with("owner")


async def test_long_session_chunks_turns_with_monotonic_timestamps_and_per_chunk_evidence(
    ingest_request,
):
    ingest_request.messages = []
    for idx in range(6):
        ingest_request.messages.append(
            IngestMessage(
                role="user",
                content=f"Turn {idx} topic details: " + ("hair routine info " * 110),
                timestamp=1000 + idx * 100,
            )
        )
        ingest_request.messages.append(
            IngestMessage(
                role="assistant",
                content=f"Reply {idx}: " + ("explanation " * 40),
                timestamp=1050 + idx * 100,
            )
        )
    ingest_request.metadata = IngestMetadata(
        sessionStartedAt=1000,
        sessionEndedAt=10_000,
        messageCount=len(ingest_request.messages),
    )

    episode_calls = []

    async def fake_add_episode(**kwargs):
        idx = len(episode_calls) + 1
        episode_calls.append(kwargs)
        return SimpleNamespace(
            nodes=[object()],
            edges=[object(), object()],
            episode=SimpleNamespace(uuid=f"ep-{idx}"),
        )

    changed = AsyncMock()
    service = IngestionService(SimpleNamespace(add_episode=fake_add_episode), "test-model", changed)
    service._summarize_episode = AsyncMock(side_effect=lambda body: f"summary:{body[:16]}")
    service._store_episode_evidence = AsyncMock()
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)

    assert len(episode_calls) >= 2
    assert [c["name"] for c in episode_calls] == [
        f"session_session_part_{i}" for i in range(1, len(episode_calls) + 1)
    ]
    ref_times = [c["reference_time"] for c in episode_calls]
    assert ref_times == sorted(ref_times)
    assert len(set(ref_times)) == len(ref_times)
    assert ref_times[-1].timestamp() == pytest.approx(10.0)
    combined_bodies = "\n\n".join(c["episode_body"] for c in episode_calls)
    for idx in range(6):
        assert f"Turn {idx} topic details:" in combined_bodies
    assert service._store_episode_evidence.await_count == len(episode_calls)
    changed.assert_awaited_once_with("owner")

    job = get_job(ingest_request.jobId)
    assert job.status == "completed"
    assert job.nodes_extracted == len(episode_calls)
    assert job.edges_extracted == 2 * len(episode_calls)
    assert job.episode_id == f"ep-{len(episode_calls)}"


def test_huge_session_caps_chunks_without_dropping_any_messages(ingest_request):
    ingest_request.messages = [
        ingest_request.messages[0].model_copy(
            update={"content": f"Message {i}: " + ("x" * 3000), "timestamp": 1000 + i}
        )
        for i in range(25)
    ]
    service = IngestionService(SimpleNamespace(), "test-model")
    chunks = service._chunk_messages(ingest_request.messages)
    assert len(chunks) <= 10
    assert max(len(chunk) for chunk in chunks) <= 3
    flattened = [msg for chunk in chunks for msg in chunk]
    assert flattened == ingest_request.messages


async def test_partial_chunk_failure_continues_later_chunks_and_notifies_hydration(
    ingest_request, monkeypatch
):
    monkeypatch.setattr("app.services.ingestion.CHUNK_RETRY_DELAY_SECONDS", 0)
    ingest_request.messages = [
        IngestMessage(
            role="user",
            content=f"Topic {i}: " + ("details " * 500),
            timestamp=1000 + i * 100,
        )
        for i in range(3)
    ]
    ingest_request.metadata = IngestMetadata(
        sessionStartedAt=1000,
        sessionEndedAt=5000,
        messageCount=3,
    )
    attempted_names = []

    async def flaky_add_episode(**kwargs):
        attempted_names.append(kwargs["name"])
        if kwargs["name"].endswith("_part_2"):
            raise RuntimeError("transient openrouter error")
        return SimpleNamespace(
            nodes=[object()],
            edges=[object()],
            episode=SimpleNamespace(uuid=f"ep-{kwargs['name']}"),
        )

    changed = AsyncMock()
    service = IngestionService(
        SimpleNamespace(add_episode=flaky_add_episode), "test-model", changed
    )
    service._summarize_episode = AsyncMock(return_value="chunk summary")
    service._store_episode_evidence = AsyncMock()
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)

    assert attempted_names == [
        "session_session_part_1",
        "session_session_part_2",
        "session_session_part_2",
        "session_session_part_3",
    ]
    assert service._store_episode_evidence.await_count == 2
    changed.assert_awaited_once_with("owner")
    job = get_job(ingest_request.jobId)
    assert job.status == "failed"
    assert "transient openrouter error" in job.error


async def test_transient_chunk_error_succeeds_on_retry(ingest_request, monkeypatch):
    monkeypatch.setattr("app.services.ingestion.CHUNK_RETRY_DELAY_SECONDS", 0)
    ingest_request.messages = [
        IngestMessage(
            role="user",
            content=f"Topic {i}: " + ("details " * 500),
            timestamp=1000 + i * 100,
        )
        for i in range(2)
    ]
    ingest_request.metadata = IngestMetadata(
        sessionStartedAt=1000,
        sessionEndedAt=5000,
        messageCount=2,
    )
    part2_attempts = 0

    async def recovering_add_episode(**kwargs):
        nonlocal part2_attempts
        if kwargs["name"].endswith("_part_2"):
            part2_attempts += 1
            if part2_attempts == 1:
                raise RuntimeError("temporary 502")
        return SimpleNamespace(
            nodes=[object()],
            edges=[object()],
            episode=SimpleNamespace(uuid=f"ep-{kwargs['name']}"),
        )

    changed = AsyncMock()
    service = IngestionService(
        SimpleNamespace(add_episode=recovering_add_episode), "test-model", changed
    )
    service._summarize_episode = AsyncMock(return_value="chunk summary")
    service._store_episode_evidence = AsyncMock()
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)

    assert part2_attempts == 2
    assert service._store_episode_evidence.await_count == 2
    changed.assert_awaited_once_with("owner")
    assert get_job(ingest_request.jobId).status == "completed"


async def test_resubmit_skips_already_ingested_chunks(ingest_request):
    ingest_request.messages = [
        IngestMessage(
            role="user",
            content=f"Topic {i}: " + ("details " * 500),
            timestamp=1000 + i * 100,
        )
        for i in range(2)
    ]
    ingest_request.metadata = IngestMetadata(
        sessionStartedAt=1000,
        sessionEndedAt=5000,
        messageCount=2,
    )

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def run(self, query, **params):
            existing = (
                {"uuid": "existing-part-1"}
                if params["episode_name"] == "session_session_part_1"
                else None
            )
            return SimpleNamespace(single=AsyncMock(return_value=existing))

    added_names = []

    async def fake_add_episode(**kwargs):
        added_names.append(kwargs["name"])
        return SimpleNamespace(
            nodes=[object()],
            edges=[object()],
            episode=SimpleNamespace(uuid="new-part-2"),
        )

    graph = SimpleNamespace(
        driver=SimpleNamespace(session=lambda: FakeSession()),
        add_episode=fake_add_episode,
    )
    changed = AsyncMock()
    service = IngestionService(graph, "test-model", changed)
    service._summarize_episode = AsyncMock(return_value="chunk 2 summary")
    service._store_episode_evidence = AsyncMock()
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)

    assert added_names == ["session_session_part_2"]
    service._store_episode_evidence.assert_awaited_once()
    changed.assert_awaited_once_with("owner")
    job = get_job(ingest_request.jobId)
    assert job.status == "completed"
    assert job.episode_id == "new-part-2"


@pytest.mark.parametrize("failure", [None, "luna", "storage"])
async def test_session_synthesis_uses_originals_validates_sources_and_keeps_graph_on_failure(
    ingest_request, monkeypatch, failure
):
    import json

    monkeypatch.setattr(
        "app.services.session_synthesis.tiktoken.get_encoding",
        lambda _: SimpleNamespace(encode_ordinary=lambda s: s),
    )
    original = "Mi explicación previa. " * 80 + "Podría deberse al viento."
    revised = "Notas. " * 130 + "La alternativa es la humedad, pendiente de medir."
    ingest_request.messages = [
        IngestMessage(role=role, content=body, timestamp=1000 + i)
        for i, (role, body) in enumerate(
            [
                ("user", "Primer mensaje. " * 250),
                ("assistant", original),
                ("user", "Lo descarté. " * 300),
                ("assistant", revised),
            ]
        )
    ]
    ingest_request.messages[0].images = ["private-image-url"]
    luna = SimpleNamespace(
        generate_response=AsyncMock(
            return_value={
                "brief": "Revisar la hipótesis.",
                "reasoning": "Se descartó el viento. Queda por medir la humedad.",
                "contributions": [
                    dict(turn=1, summary="Invented user evidence", quote="Primer mensaje."),
                    dict(turn=2, summary="Propuso el viento.", quote="A fabricated quote"),
                    dict(
                        turn=4,
                        summary="Propuso estudiar la humedad.",
                        quote="La alternativa es la humedad, pendiente de medir.",
                    ),
                    dict(turn=99, summary="Invalid turn", quote="Another quote"),
                ],
            }
        )
    )
    if failure == "luna":
        luna.generate_response.side_effect = TimeoutError()
    db = SimpleNamespace(execute_query=AsyncMock(return_value=([{"id": "ep2"}], None, None)))
    if failure == "storage":
        db.execute_query.side_effect = TimeoutError()
    graph = SimpleNamespace(
        driver=db,
        add_episode=AsyncMock(
            side_effect=[
                SimpleNamespace(nodes=[], edges=[], episode=SimpleNamespace(uuid=f"ep{i}"))
                for i in (1, 2)
            ]
        ),
        llm_client=SimpleNamespace(generate_response=AsyncMock(return_value={"summary": "Digest"})),
    )
    changed = AsyncMock()
    service = IngestionService(graph, "model", changed, synthesis_llm=luna)
    create_job(ingest_request.jobId, ingest_request.userId, ingest_request.sessionId)
    await service._process_background(ingest_request.jobId, ingest_request)
    assert get_job(ingest_request.jobId).status == "completed"
    changed.assert_awaited_once_with("owner")
    payload = luna.generate_response.await_args.args[0][-1].content
    assert "private-image-url" not in payload
    assert [t["text"] for t in json.loads(payload)["turns"]] == [
        m.content for m in ingest_request.messages
    ]
    first, second = [call.kwargs["episode_body"] for call in graph.add_episode.await_args_list]
    assert (
        ingest_request.messages[0].content in first and ingest_request.messages[2].content in second
    )
    if failure == "luna":
        assert original[:300] + "..." in first
        db.execute_query.assert_not_awaited()
        return
    assert "Invented user evidence" not in first
    assert "Propuso el viento." in first and "Propuso estudiar la humedad." in second
    assert "unverified" in second
    saved = db.execute_query.await_args.kwargs
    assert saved["parts"] == ["ep1", "ep2"] and saved["anchor"] == "ep2"
    assert saved["quotes"] == ["#4: La alternativa es la humedad, pendiente de medir."]


async def test_synthesis_carries_the_previous_account_forward_without_renumbering(monkeypatch):
    import json

    from app.services import session_synthesis

    monkeypatch.setattr(
        session_synthesis.tiktoken,
        "get_encoding",
        lambda _: SimpleNamespace(encode_ordinary=lambda s: [1]),
    )
    monkeypatch.setattr(session_synthesis, "WINDOW_TOKENS", 6)
    llm = SimpleNamespace(
        generate_response=AsyncMock(
            side_effect=[
                dict(brief="Initial", reasoning="First account", contributions=[]),
                dict(
                    brief="Updated",
                    reasoning="Latest revision",
                    contributions=[dict(turn=4, summary="New interpretation", quote="")],
                ),
            ]
        )
    )
    messages = [
        IngestMessage(role=role, content=f"turn {i}", timestamp=i)
        for i, role in enumerate(["user", "assistant"] * 2)
    ]
    result = await session_synthesis.synthesize(llm, messages)
    assert result.reasoning == "Latest revision" and result.contributions[0].turn == 4
    payload = json.loads(llm.generate_response.await_args.args[0][-1].content)
    assert payload["previous"] == "First account"
    assert [t["turn"] for t in payload["turns"]] == [3, 4]


@pytest.mark.parametrize("repair", ["valid", "too_long", "timeout"])
async def test_overlong_synthesis_repairs_only_the_draft_and_keeps_original_evidence(
    monkeypatch, repair
):
    import json

    from app.services import session_synthesis as ss

    monkeypatch.setattr(
        ss.tiktoken, "get_encoding", lambda _: SimpleNamespace(encode_ordinary=list)
    )
    messages = [
        IngestMessage(role="user", content="private original", timestamp=1),
        IngestMessage(role="assistant", content="Falta medir la humedad.", timestamp=2),
    ]
    draft = dict(
        brief="Antecedente. " * 70,
        reasoning="Inicio. " + "Otro detalle. " * 350 + "Corrección final.",
        contributions=[dict(turn=2, summary="Se propuso medir.", quote="Falta medir la humedad.")],
    )
    reply = {
        "valid": dict(brief="Tema", reasoning="Corrección final."),
        "too_long": draft,
        "timeout": TimeoutError(),
    }[repair]
    llm = SimpleNamespace(generate_response=AsyncMock(side_effect=[draft, reply]))
    result = await ss.synthesize(llm, messages)
    assert result and len(result.brief) <= 750 and len(result.reasoning) <= 4500
    assert result.reasoning.endswith("Corrección final.")
    assert result.contributions[0].quote == messages[1].content
    assert llm.generate_response.await_count == 2
    prompt = llm.generate_response.await_args.args[0][-1].content
    assert "private original" not in prompt and "contributions" not in json.loads(prompt)
    assert "Corrección final." in prompt
    if repair == "valid":
        assert result.brief == "Tema"


async def test_ingests_do_not_overlap_heavy_background_work(ingest_request):
    started, release = asyncio.Event(), asyncio.Event()

    async def add(**kwargs):
        started.set()
        await release.wait()
        return SimpleNamespace(nodes=[], edges=[], episode=None)

    graph = SimpleNamespace(add_episode=AsyncMock(side_effect=add))
    service = IngestionService(graph, "test")
    other = ingest_request.model_copy(update={"jobId": uuid4().hex, "sessionId": "other"})
    try:
        await service.accept_session(ingest_request)
        await asyncio.wait_for(started.wait(), 1)
        await service.accept_session(other)
        await asyncio.sleep(0)
        assert graph.add_episode.await_count == 1
    finally:
        release.set()
        for _ in range(10):
            await asyncio.sleep(0)
        remove_job(other.jobId)
    assert graph.add_episode.await_count == 2


async def test_truncated_json_gets_only_one_retry_and_retains_latest_turn(monkeypatch):
    from app.services import session_synthesis as ss

    monkeypatch.setattr(
        ss.tiktoken, "get_encoding", lambda _: SimpleNamespace(encode_ordinary=list)
    )
    messages = [
        IngestMessage(
            role="assistant", content=f"Observation {n} in the final report.", timestamp=n
        )
        for n in range(17)
    ]
    contributions = [
        dict(turn=n, summary="Observation", quote=msg.content) for n, msg in enumerate(messages, 1)
    ]
    llm = SimpleNamespace(
        generate_response=AsyncMock(
            side_effect=[
                {"brief": "incomplete"},
                dict(brief="Summary", reasoning="Latest changes", contributions=contributions),
            ]
        )
    )
    result = await ss.synthesize(llm, messages)
    assert result and len(result.contributions) == 16
    assert result.contributions[-1].quote == messages[-1].content
    assert llm.generate_response.await_count == 2
    llm.generate_response = AsyncMock(return_value={"brief": "incomplete"})
    assert await ss.synthesize(llm, messages) is None
    assert llm.generate_response.await_count == 2


def test_one_oversized_turn_keeps_original_text_and_number_across_windows(monkeypatch):
    from app.services import session_synthesis as ss

    monkeypatch.setattr(
        ss.tiktoken, "get_encoding", lambda _: SimpleNamespace(encode_ordinary=list)
    )
    monkeypatch.setattr(ss, "WINDOW_TOKENS", 150)
    text = "Mis observaciones. " * 35 + "Corrección."
    windows = list(ss._windows([IngestMessage(role="assistant", content=text, timestamp=1)]))
    assert len(windows) > 1
    assert all(len(w) == 1 and w[0]["turn"] == 1 for w in windows)
    assert "".join(w[0]["text"] for w in windows) == text
