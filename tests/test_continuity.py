from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.services.continuity import build_index, recall_continuity, search_phrases


async def test_index_only_preserves_verbatim_user_evidence():
    quote = "Antes me costaba escribir y ahora avanzo cada tarde."
    graph = SimpleNamespace(
        llm_client=SimpleNamespace(
            generate_response=AsyncMock(
                return_value={
                    "items": [
                        {"kind": "change", "quote": quote},
                        {"kind": "change", "quote": quote},
                        {"kind": "experience", "quote": "The assistant's unsupported inference."},
                    ]
                }
            )
        ),
        embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0, 0.0])),
    )
    result = await build_index(graph, "Progreso al escribir.", [quote])
    assert result["quotes"] == [quote]
    assert result["kinds"] == ["change"]
    graph.llm_client.generate_response.side_effect = RuntimeError("service down")
    result = await build_index(graph, "Existing digest", [quote])
    assert result["quotes"] == [] and result["vector"]
    graph.llm_client.generate_response.reset_mock()
    await build_index(graph, "An older summary", None)
    graph.llm_client.generate_response.assert_not_called()


def test_search_separates_an_underlying_pattern_from_the_trigger():
    text = "Apareció justo antes de viajar. En general me cuesta imaginar mi futuro. Hoy fue más intenso."
    assert "En general me cuesta imaginar mi futuro" in search_phrases(text, "")[0]
    assert len(search_phrases(text, "")) == 2
    assert not search_phrases("Gracias!", "private detail")
    assert "private detail" not in " ".join(
        search_phrases("Cambiando de tema, hablemos de cocina", "private detail")
    )


async def test_semantic_recall_is_scoped_and_degrades_to_existing_search():
    graph = SimpleNamespace(
        driver=SimpleNamespace(
            execute_query=AsyncMock(
                return_value=(
                    [
                        dict(
                            owner="other",
                            text="private",
                            kind="fact",
                            score=0.99,
                            date="2025-10-10",
                        ),
                        dict(
                            owner="me",
                            text="Reaprendí a pintar.",
                            kind="fact",
                            score=0.94,
                            date="2025-10-10",
                        ),
                        dict(
                            owner="me",
                            text="Reaprendí a pintar.",
                            kind="fact",
                            score=0.94,
                            date="2025-10-10",
                        ),
                    ],
                    None,
                    None,
                )
            )
        ),
        embedder=SimpleNamespace(create=AsyncMock(return_value=[1.0, 0.0])),
    )
    stats = {}
    result = await recall_continuity(
        graph, "me", "Cómo ha cambiado mi relación con el arte", "", stats
    )
    assert result.count("Reaprendí") == 1 and "private" not in result
    assert "working hypotheses" in result
    assert "Avoid guessing a mechanism" not in result
    assert graph.driver.execute_query.await_args.kwargs["user"] == "me"
    graph.embedder.create.side_effect = RuntimeError("unavailable")
    assert not await recall_continuity(graph, "me", "Cómo avanza mi proyecto", "", stats)
    assert stats["continuity_error"]


async def test_one_embedding_failure_does_not_drop_other_results():
    graph = SimpleNamespace(
        driver=SimpleNamespace(
            execute_query=AsyncMock(
                return_value=(
                    [
                        dict(
                            owner="me",
                            kind="episode",
                            text="A digest",
                            quotes=["I started painting again."],
                            kinds=["change"],
                            date="2026-01-02",
                        )
                    ],
                    None,
                    None,
                )
            )
        ),
        embedder=SimpleNamespace(create=AsyncMock(side_effect=[TimeoutError(), [1.0, 0.0]])),
    )
    stats = {}
    text = await recall_continuity(
        graph, "me", "I felt tired. I used to paint a landscape every Friday.", "", stats
    )
    assert "I started painting again." in text
    assert stats["continuity_records"] == 1 and stats["continuity_error"]
    assert graph.driver.execute_query.await_args.kwargs["vecs"] == [[1.0, 0.0]]
