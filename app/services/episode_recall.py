"""Read bounded, attributed conversation excerpts from the existing Neo4j episode index."""

import json
import logging
import re
import unicodedata

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.helpers import lucene_sanitize
from graphiti_core.search.search_utils import fulltext_query

logger = logging.getLogger(__name__)

_MAX_USER_TURNS = 24
_MAX_TURN_CHARS = 1200
_MAX_SUMMARY_CHARS = 600
_MAX_SUMMARY_FETCH_CHARS = _MAX_SUMMARY_CHARS + 50
_MAX_LEGACY_CHARS = 3600
# Lucene ranks before Cypher can exclude corrections and retired evidence.
_CANDIDATE_SCAN_LIMIT = 100
_EPISODE_CANDIDATES = 8
_MAX_EXCERPTS = 2
_PASSAGE_CHARS = 250
_WORD = re.compile(r"[^\W_]+")
_COMMON_WORDS = frozenset(
    "aca acerca acuerdas ai al algo alla anoche asi ayer bastante bien claro como comente "
    "con conmigo contigo conte cosas creo cual cuales cuando cuanto cuentame dale dame de "
    "del desde detalle detalles dije dijo donde dos el ella ellas ellos en era es esa esas "
    "ese eso esta estamos estan estas este esto estos explicame fue fui genial gracias habla "
    "hablamos hable hace hacer hay haz hola hoy la las le les listo lo los luego mas me mejor "
    "mencione mi mis mucho muy ni no nos o ok okay opinas otra otro para paso perfecto pero "
    "platique poco por porque puede puedes pudo que queda quien quiero recuerda recuerdas "
    "referia respecto sabe sabes se semana seria si sido sigue sin sobre son su sus tambien "
    "te tengo tenia tiene tienes toda todas todo todos tu tus un una uno usted va vale vamos "
    "vez y ya yo about all also alright am an and are as at been but by can could did discuss "
    "discussed do does earlier for from go had has have hello how i if in is it just last "
    "like me mention mentioned more my no not of on or our perfect please previously recall "
    "remember said say share shared she so some sure talk talked than thanks that the their "
    "them then there these they thing this those time to told tell tomorrow too up us was "
    "we were what when where which who why will with would yesterday you your".split()
)


# Check original correction episodes, including ones that never became graph edges.
# The cutoff deliberately excludes older verbatim evidence for this user: old
# message bodies cannot tell us which sentences a later correction superseded.
def eligible_episode(*, previous_session: bool = False) -> str:
    # A dated transcript can mention relationships which had already ended.
    # Require both the effective end and recorded expiry before the first quoted
    # message. An expiry recorded later can be a retroactive correction.
    already_closed = (
        """
                WHEN CASE WHEN r.invalid_at IS NULL OR r.expired_at IS NULL THEN false
                    ELSE localdatetime({datetime:r.invalid_at}) <
                            localdatetime({datetime:datetime({epochMillis:$start})})
                        AND localdatetime({datetime:r.expired_at}) <
                            localdatetime({datetime:datetime({epochMillis:$start})})
                    END THEN false
    """
        if previous_session
        else ""
    )
    return (
        """
WHERE e.group_id = $user AND e.source = 'message'
    AND CASE WHEN coalesce(e.valid_at,e.created_at) IS NULL THEN false
        ELSE correction_cutoff IS NULL OR
        localdatetime({datetime:coalesce(e.valid_at, e.created_at)}) > correction_cutoff END
    AND NOT EXISTS {
        UNWIND coalesce(e.entity_edges, []) AS edge_id
        MATCH ()-[r:RELATES_TO {uuid: edge_id, group_id: $user}]->()
        // Graphiti also links the new episode to relationships it invalidated.
        // A relationship already ended when originally reported is historical evidence.
        WHERE e.uuid IN r.episodes
            AND CASE WHEN coalesce(e.valid_at,e.created_at) IS NULL THEN true
"""
        + already_closed
        + """
                WHEN r.invalid_at IS NULL THEN r.expired_at IS NOT NULL
                WHEN localdatetime({datetime:r.invalid_at}) > localdatetime() THEN false
                WHEN localdatetime({datetime:r.invalid_at}) >
                    localdatetime({datetime:coalesce(e.valid_at, e.created_at)}) THEN true
                // A later retroactive edit invalidates even the verbatim excerpt.
                // For legacy episodes require simultaneous creation and expiry.
                WHEN r.created_at IS NULL OR r.expired_at IS NULL THEN true
                WHEN e.recall_closed_edges IS NOT NULL THEN NOT r.uuid IN e.recall_closed_edges
                ELSE localdatetime({datetime:r.expired_at}) <> localdatetime({datetime:r.created_at})
                END
    }
"""
    )


CORRECTION_CUTOFF = """
CALL {
 MATCH (c:Episodic {group_id:$user, source:'text'})
 WHERE c.name IN ['user_memory_correction','notion_correction']
 RETURN max(CASE WHEN c.created_at IS NULL THEN localdatetime()
                 ELSE localdatetime({datetime:c.created_at}) END) AS correction_cutoff
}
"""

ELIGIBLE_EPISODE = eligible_episode()

_EPISODE_SEARCH = (
    """
CALL {
    CALL db.index.fulltext.queryNodes('episode_content', $correction_query)
    YIELD node AS correction
    WHERE correction.group_id = $user AND correction.source = 'text'
        AND correction.name IN ['user_memory_correction', 'notion_correction']
    RETURN max(CASE WHEN correction.created_at IS NULL THEN localdatetime() ELSE localdatetime({datetime:correction.created_at}) END) AS correction_cutoff
}
CALL db.index.fulltext.queryNodes('episode_content', $query, {limit: $scan_limit})
YIELD node AS e, score
"""
    + ELIGIBLE_EPISODE
    + """
// Later turns from legacy transcripts without summaries cannot be used as attributed evidence.
WITH e, score
ORDER BY (e.recall_user_turns IS NULL AND e.summary IS NULL), score DESC, e.created_at DESC, e.uuid LIMIT $limit
// Retrieve only closed intervals already historical when originally reported.
// A later invalidation or correction must never be resurrected as history.
CALL {
    WITH e
    UNWIND coalesce(e.entity_edges, []) AS id
    MATCH (a)-[h:RELATES_TO {uuid:id, group_id:$user}]->(b)
    WHERE a.group_id=$user AND b.group_id=$user AND e.uuid IN h.episodes
      AND CASE WHEN h.valid_at IS NULL OR h.invalid_at IS NULL OR h.created_at IS NULL
               OR coalesce(e.valid_at,e.created_at) IS NULL THEN false
          ELSE localdatetime({datetime:h.valid_at}) < localdatetime({datetime:h.invalid_at})
            AND localdatetime({datetime:h.invalid_at}) <= localdatetime({datetime:coalesce(e.valid_at,e.created_at)})
            AND localdatetime({datetime:h.created_at}) >= localdatetime({datetime:h.invalid_at})
          END
      AND size(h.fact) <= 500
    WITH h ORDER BY h.invalid_at DESC,h.uuid LIMIT 6
    RETURN collect({fact:h.fact, start:toString(h.valid_at), end:toString(h.invalid_at)}) AS periods
}
RETURN periods,e.group_id AS owner, toString(coalesce(e.valid_at,e.created_at)) AS date,
    left(e.summary, $max_summary_chars) AS summary,
    [message IN e.recall_user_turns[..$max_turns] | left(message, $max_turn_chars)] AS user_turns,
    CASE WHEN e.recall_user_turns IS NULL
        THEN left(e.content, $legacy_chars) END AS legacy_content
ORDER BY (e.recall_user_turns IS NULL AND e.summary IS NULL), score DESC, e.created_at DESC, e.uuid
"""
)


def _word(value: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", value.casefold())
        if not unicodedata.combining(char)
    )


def _term(value: str) -> str:
    word = _word(value)
    return word if len(word) >= 2 and word not in _COMMON_WORDS else ""


def episode_query_terms(text: str) -> set[str]:
    return {word for raw in _WORD.findall(text) if (word := _term(raw))}


def bounded_user_turns(messages: list[str]) -> list[str]:
    """Preserve typed user turns with a bounded size and sample both ends of long sessions."""
    if len(messages) > _MAX_USER_TURNS:
        head_count = _MAX_USER_TURNS // 3
        tail_count = _MAX_USER_TURNS - head_count
        messages = messages[:head_count] + messages[-tail_count:]
    turns = []
    for text in messages:
        text = text.strip()
        if len(text) > _MAX_TURN_CHARS:
            half = (_MAX_TURN_CHARS - 5) // 2
            text = text[:half].rsplit(" ", 1)[0] + " […] " + text[-half:].split(" ", 1)[-1]
        if text:
            turns.append(text)
    return turns


def _clean_summary(value: object) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = " ".join(value.split())
    if len(cleaned) <= _MAX_SUMMARY_CHARS:
        return cleaned
    return cleaned[: _MAX_SUMMARY_CHARS - 1].rsplit(" ", 1)[0] + "…"


def _format_recalled_episode(date: str, summary: str, excerpt: str) -> str:
    if summary and excerpt:
        return (
            f"- [Conversation {date}] Summary: {json.dumps(summary, ensure_ascii=False)} | "
            f"User excerpt: {json.dumps(excerpt, ensure_ascii=False)}"
        )
    if summary:
        return f"- [Conversation {date}] Summary: {json.dumps(summary, ensure_ascii=False)}"
    return f"- [Conversation {date}] {json.dumps(excerpt, ensure_ascii=False)}"


def _legacy_first_user_turn(content: str) -> list[str]:
    # The first prefix is authored by Cortex. Later prefixes could be literal
    # dialogue produced by an assistant, so they cannot safely establish authorship.
    if not content.startswith("User: "):
        return []
    first_turn, _, _ = content[len("User: ") :].partition("\n\nAssistant: ")
    return [first_turn]


def _best_passage(turns: list[str], terms: set[str]) -> tuple[str, set[str]]:
    passages: list[tuple[str, set[str]]] = []
    for turn in turns:
        previous_start = -_PASSAGE_CHARS
        for match in _WORD.finditer(turn):
            if _term(match.group()) not in terms:
                continue
            left = max(0, match.start() - (_PASSAGE_CHARS // 3))
            if left < previous_start + _PASSAGE_CHARS // 3:
                continue
            previous_start = left
            right = min(len(turn), left + _PASSAGE_CHARS - 2)
            excerpt = turn[left:right]
            if left:
                excerpt = "…" + excerpt.split(" ", 1)[-1]
            if right < len(turn):
                excerpt = excerpt.rsplit(" ", 1)[0] + "…"
            covered = episode_query_terms(excerpt) & terms
            if covered:
                passages.append((excerpt.strip(), covered))
    if not passages:
        return "", set()

    first = max(range(len(passages)), key=lambda index: len(passages[index][1]))
    excerpt, covered = passages[first]
    missing = terms - covered
    second = max(range(len(passages)), key=lambda index: len(passages[index][1] & missing))
    if passages[second][1] & missing:
        return (
            " […] ".join(passages[index][0] for index in sorted((first, second))),
            covered | passages[second][1],
        )
    return excerpt, covered


async def recall_episode_excerpts(
    driver: GraphDriver, query: str, user_id: str, *, stats: dict | None = None
) -> list[str]:
    query = unicodedata.normalize("NFC", query)
    terms = episode_query_terms(query)
    if not terms:
        return []
    # Lucene's analyzer preserves accents. Search the spelling as entered
    # alongside folded variants, then require normalized matches in attributed
    # user text (or stored session summaries for legacy multi-turn episodes).
    variants = {
        lucene_sanitize(word) + ("~1" if word.isalpha() and len(word) >= 3 else "")
        for word in terms
    }
    variants.update(
        lucene_sanitize(raw.casefold())
        for raw in _WORD.findall(query)
        if (term := _term(raw)) and raw.casefold() != term
    )
    lexical_terms = " OR ".join(sorted(variants))
    scope = fulltext_query("message", [user_id], driver)
    text_scope = fulltext_query("text", [user_id], driver)
    # Wait for evidence even when the graph search finishes first. Caller
    # cancellation and driver errors still propagate to the retrieval layer.
    rows, _, _ = await driver.execute_query(
        _EPISODE_SEARCH,
        query=f"({scope}) AND source:message AND content:({lexical_terms})",
        correction_query=f"({text_scope}) AND source:text",
        user=user_id,
        scan_limit=_CANDIDATE_SCAN_LIMIT,
        limit=_EPISODE_CANDIDATES,
        max_turns=_MAX_USER_TURNS,
        max_turn_chars=_MAX_TURN_CHARS,
        max_summary_chars=_MAX_SUMMARY_FETCH_CHARS,
        legacy_chars=_MAX_LEGACY_CHARS,
        routing_="r",
    )

    if stats is not None:
        stats["episode_candidates"] = len(rows)
    minimum_matches = min(2, len(terms))
    ranked: dict[str, tuple[int, bool, str, str, str, str]] = {}
    for row in rows:
        if row["owner"] != user_id:
            continue
        has_typed_turns = row["user_turns"] is not None
        turns = (
            row["user_turns"]
            if has_typed_turns
            else _legacy_first_user_turn(row["legacy_content"] or "")
        )
        excerpt, excerpt_covered = _best_passage(turns, terms)
        summary = _clean_summary(row.get("summary"))
        summary_covered = episode_query_terms(summary) & terms if summary else set()
        if has_typed_turns and not excerpt_covered:
            continue
        covered = excerpt_covered | summary_covered
        if len(covered) >= minimum_matches:
            date = (row["date"] or "unknown date")[:10]
            key = excerpt or summary
            history = ""
            for period in row.get("periods") or []:
                if len(episode_query_terms(period["fact"]) & terms) >= minimum_matches:
                    history = (
                        f"Closed historical interval {period['start'][:10]} to {period['end'][:10]} "
                        f"(not current): {json.dumps(period['fact'], ensure_ascii=False)}"
                    )
                    break
            candidate = (len(covered), bool(summary), date, summary, excerpt, history)
            existing = ranked.get(key)
            if existing is None or candidate[:3] > existing[:3]:
                ranked[key] = candidate
    best = sorted(ranked.values(), key=lambda item: item[:3], reverse=True)[:_MAX_EXCERPTS]
    return [
        _format_recalled_episode(date, summary, excerpt) + ("\n" + history if history else "")
        for _, _, date, summary, excerpt, history in best
    ]
