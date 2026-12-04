"""Retrieve bounded quotes from original conversations using Graphiti's episode index."""

import asyncio
import json
import logging
import re
from textwrap import shorten

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_utils import episode_fulltext_search

logger = logging.getLogger(__name__)

EPISODE_SEARCH_TIMEOUT_SECONDS = 1.0
_EPISODE_CANDIDATES = 6
_MAX_EXCERPTS = 2
_PASSAGE_CHARS = 250
_MESSAGE_BOUNDARY = re.compile(r"(?:\A|\n\n)(User|Assistant): ")
_PARAGRAPH_BOUNDARY = re.compile(r"\n\s*\n|(?<=[.!?])\s+")
_WORD = re.compile(r"[^\W\d_]{4,}")
_COMMON_WORDS = frozenset(
    "como cómo cuando cuándo donde dónde esto esta este eso esas esos hace habló "
    "para pero porque poco puede puedes quiero sobre tienes todo todos what when "
    "where which with from could would should about this that these those tell "
    "hola hello gracias thanks recuerdas remember".split()
)


def _terms(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold())) - _COMMON_WORDS


def _best_user_excerpt(content: str, query_terms: set[str]) -> str:
    parts = _MESSAGE_BOUNDARY.split(content)
    candidates: list[tuple[str, set[str]]] = []
    for speaker, message in zip(parts[1::2], parts[2::2], strict=True):
        if speaker != "User":
            continue
        # Score only the text that can fit in the quote, not the entire turn.
        for passage in _PARAGRAPH_BOUNDARY.split(message):
            excerpt = shorten(passage, width=_PASSAGE_CHARS, placeholder="…")
            matches = _terms(excerpt) & query_terms
            if matches:
                candidates.append((excerpt, matches))
    if not candidates:
        return ""

    first = max(range(len(candidates)), key=lambda index: len(candidates[index][1]))
    missing = query_terms - candidates[first][1]
    second = max(range(len(candidates)), key=lambda index: len(candidates[index][1] & missing))
    if candidates[second][1] & missing:
        return " […] ".join(candidates[index][0] for index in sorted((first, second)))
    return candidates[first][0]


async def recall_episode_excerpts(driver: GraphDriver, query: str, user_id: str) -> list[str]:
    terms = _terms(query)
    if not terms:
        return []
    try:
        async with asyncio.timeout(EPISODE_SEARCH_TIMEOUT_SECONDS):
            episodes = await episode_fulltext_search(
                driver, query, SearchFilters(), group_ids=[user_id], limit=_EPISODE_CANDIDATES
            )
    except TimeoutError:
        return []
    except Exception:
        logger.warning("Episode recall failed; continuing with graph memory", exc_info=True)
        return []

    excerpts = {}
    for episode in episodes:
        if episode.group_id != user_id or episode.source != EpisodeType.message:
            continue
        excerpt = _best_user_excerpt(episode.content, terms)
        if excerpt:
            date = episode.valid_at.strftime("%Y-%m-%d") if episode.valid_at else "unknown date"
            excerpts.setdefault(
                excerpt, f"- [Conversation {date}] {json.dumps(excerpt, ensure_ascii=False)}"
            )
        if len(excerpts) >= _MAX_EXCERPTS:
            break
    return list(excerpts.values())
