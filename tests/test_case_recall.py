import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.schemas.models import (
    ChatCompletionRequest,
    ChatMessage,
    CompilationMetadataResponse,
    IngestMessage,
)
from app.services.attachment_evidence import extract_documents
from app.services.case_recall import recall_case, resolve_subject, subject
from app.services.graph_rag import maybe_run_graph_rag


def record(day, text, docs=(), owner="owner"):
    return dict(owner=owner, id=day, date=day, digest=text, docs=docs, turns=[])


def test_keep_subject_until_switch_or_reset():
    turns = [
        "Esta es la fórmula para Andrea",
        "¿Otras alternativas?",
        "El diagnóstico del que hablamos antes",
    ]
    assert subject(turns) == "andrea"
    assert subject(turns + ["Ahora es para Julia"]) == "julia"
    assert not subject(turns + ["Cambiando de tema, hablemos de mi trabajo"])
    assert not subject(turns + ["Para Andrea y para María"])


@pytest.mark.parametrize("index", [1, 2, 3])
async def test_subject_timeline_reaches_model_without_exact_word_match(index):
    turns = [
        "Esta es la fórmula para Andrea",
        "¿Hay otras opciones para la infección?",
        "Es la ileítis de la que hablamos antes",
    ]
    records = [
        record("2026-12-11", "Andrea volvió de viaje."),
        record("2026-12-12", "Andrea quedó hospitalizada.", ["Informe: ileítis."]),
        record("2026-12-14", "Andrea privada", owner="different"),
        record("2026-12-14", "Otro paciente"),
    ]

    async def run(q, **kwargs):
        assert kwargs["user"] == "owner"
        return (records if kwargs.get("subject") == "andrea" else [], None, None)

    graph = SimpleNamespace(
        driver=SimpleNamespace(
            execute_query=AsyncMock(side_effect=run), provider="neo4j", fulltext_syntax=""
        ),
        search_=AsyncMock(
            return_value=SimpleNamespace(
                edges=[
                    SimpleNamespace(uuid="old", name="RELATED", valid_at=None, fact="Otro paciente")
                ],
                nodes=[],
            )
        ),
    )
    req = ChatCompletionRequest(
        user_id="owner",
        messages=[ChatMessage(role="user", content=t) for t in turns[:index]],
        system_instruction="Instructions",
        compilationMetadata=CompilationMetadataResponse(
            is_partial=True, total_estimated_tokens=1, included_node_ids=[], included_edge_ids=[]
        ),
    )
    await maybe_run_graph_rag(req, graph)
    out = req.system_instruction
    assert (
        "hospitalizada" in out
        and "ileítis" in out
        and out.index("de viaje") < out.index("hospitalizada")
    )
    assert "privada" not in out
    assert "Otro paciente" in out.split("Related conversation history")[0]
    assert "Otro paciente" not in out.split("Related conversation history")[1]


async def test_read_only_documents_and_do_not_persist_bytes():
    data = base64.b64encode(b"\x89PNG\r\n\x1a\nabc").decode()
    item = IngestMessage(role="user", timestamp=1, content="", images=[data])
    assert data not in item.model_dump_json()
    generate = AsyncMock(
        side_effect=[
            RuntimeError(),
            SimpleNamespace(text="Informe del día"),
            SimpleNamespace(text="NONE"),
        ]
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    assert await extract_documents(client, ["bad", data, data, data]) == ["Informe del día"]


async def test_second_lookup_for_document_in_old_report():
    rows = [record("2026-12-11", "Informe de control", ["Resultado: fractura consolidada"])]
    driver = SimpleNamespace(execute_query=AsyncMock(return_value=(rows, None, None)))
    stats = {}
    result = await recall_case(driver, "owner", ["Recuerdas la fractura que te conté"], "", stats)
    assert stats["case_reminder"] and "fractura consolidada" in result


async def test_reminder_retries_with_previous_topic():
    rows = [record("2026-11-01", "Informe", ["Fractura consolidada"])]
    driver = SimpleNamespace(execute_query=AsyncMock(return_value=(rows, None, None)))
    result = await recall_case(
        driver, "owner", ["¿Cómo sigue la fractura?", "Ya te lo conté"], "", {}
    )
    assert "Fractura" in result
    assert "fractura" in driver.execute_query.await_args.kwargs["terms"]
    assert not await recall_case(driver, "owner", ["¿Recuerdas el informe?"], "", {})


@pytest.mark.parametrize(
    "turn",
    [
        "Todo está bien, gracias",
        "There is something",
        "This is my plan",
        "What was the result?",
        "Quien tiene la razón",
        "Nadie tiene idea",
        "Vengo de Bogotá",
        "voy para Navidad",
        "viajo a Lisboa",
        "mañana tiene clase",
    ],
)
def test_common_words_are_not_people(turn):
    assert not subject([turn])


def test_first_person_resets_carried_subject():
    assert subject(["El informe de Pedro", "A mí me duele la cabeza"]) == ""
    assert subject(["El informe de Pedro", "¿Ella sigue igual?", "Ahora yo tengo tos"]) == ""


async def test_camera_heic_is_read_as_document():
    data = base64.b64encode(b"\x00\x00\x00(ftypheic").decode()
    generate = AsyncMock(return_value=SimpleNamespace(text="Documento de prueba"))
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    assert await extract_documents(client, [data]) == ["Documento de prueba"]
    assert generate.await_args.kwargs["contents"][1].inline_data.mime_type == "image/heic"
    assert generate.await_args.kwargs["model"] == "gemini-4-neon"


@pytest.mark.parametrize(
    "turn",
    [
        "Aquí está el informe",
        "Todavía tiene fiebre",
        "Pero sigue con dolor",
        "Siempre está cansada",
        "Nunca volvió a llamar",
        "Aún sigue igual",
        "Ahí está el resultado",
        "Solo tiene tos",
        "Casi tiene 40",
        "Something is wrong",
        "Today was a hard day",
        "Work is stressful",
        "Soy de Barranquilla",
        "Fui a Urgencias",
        "Mi cita es para Lunes",
    ],
)
async def test_unverified_openers_cannot_create_or_replace_subject(turn):
    driver = SimpleNamespace(execute_query=AsyncMock(return_value=([], None, None)))
    assert not await resolve_subject(driver, "owner", [turn])
    assert await resolve_subject(driver, "owner", ["El informe de Andrea", turn]) == "andrea"


async def test_verified_initial_name_can_switch_person():
    driver = SimpleNamespace(
        execute_query=AsyncMock(return_value=([{"owner": "owner"}], None, None))
    )
    assert (
        await resolve_subject(driver, "owner", ["El informe de Andrea", "Pedro tiene tos"])
        == "pedro"
    )
    assert driver.execute_query.await_args.kwargs["user"] == "owner"


@pytest.mark.parametrize("status", [402, 403, 404, 429, 503, None])
async def test_document_fallback_and_cooldown(status):
    from app.core.gemini_failover import GeminiBackendFailover

    exc = RuntimeError("quota") if status else TimeoutError()
    exc.code = status
    primary = AsyncMock(side_effect=exc)
    backup = AsyncMock(return_value=SimpleNamespace(text="Informe recuperado"))

    def backend(call):
        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=call)))

    state = GeminiBackendFailover()
    data = base64.b64encode(b"\xff\xd8\xffimage").decode()
    for _ in range(2):
        assert await extract_documents(
            backend(backup), [data], primary=backend(primary), failover=state
        ) == ["Informe recuperado"]
    assert backup.await_count == 2
    assert primary.await_count == (1 if status in {402, 403, 429} else 2)


def test_manifest_deduplication_and_conflicts():
    from app.scripts.backfill_evidence import unique_entries

    entry = {"id": "1", "owner": "a"}
    assert unique_entries([entry, entry]) == [entry]
    with pytest.raises(ValueError):
        unique_entries([entry, dict(entry, owner="b")])


async def test_document_transcription_bounds_concurrent_image_buffers():
    import asyncio

    in_flight = peak = 0

    async def generate(**kwargs):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0)
        in_flight -= 1
        return SimpleNamespace(text="Texto del documento")

    data = base64.b64encode(b"\xff\xd8\xffimage").decode()
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    assert await extract_documents(client, [data] * 5) == ["Texto del documento"]
    assert peak <= 2
