"""Add evidence to eligible unindexed episodes. Read an owner-scoped JSON manifest on stdin."""

import argparse
import asyncio
import json
import sys
from collections import Counter

from app.core.config import create_genai_client, get_settings
from app.core.graphiti_client import create_graphiti
from app.services.attachment_evidence import clean_text
from app.services.continuity import _ELIGIBLE, build_index

_CONDITION = (
    _ELIGIBLE
    + """
AND e.uuid=$id AND e.name=$name AND e.continuity_v1 IS NULL
AND size(coalesce(e.attachment_evidence,[]))=0
"""
)
_READ = (
    _CONDITION
    + """
RETURN e.summary AS summary,e.recall_user_turns AS turns
"""
)
_UPDATE = (
    _CONDITION
    + """
AND coalesce(e.summary,'')=$summary AND coalesce(e.recall_user_turns,[])=$turns
SET e.attachment_evidence=$docs,e.continuity_v1=$vector,
 e.continuity_quotes=$quotes,e.continuity_kinds=$kinds,e.evidence_backfilled_at=datetime()
RETURN e.uuid AS id
"""
)


async def backfill(graph, user, entry, apply=False):
    if entry["owner"] != user or not entry["name"].startswith("session_"):
        return "mismatch"
    params = dict(user=user, id=entry["id"], name=entry["name"])
    rows, _, _ = await graph.driver.execute_query(_READ, **params, routing_="r")
    if len(rows) != 1:
        return "skipped"
    summary = rows[0]["summary"] or ""
    turns = rows[0]["turns"] or []
    docs = list(dict.fromkeys(filter(None, map(clean_text, entry["documents"]))))
    if docs and "_part_" in entry["name"]:
        return "ambiguous"
    if not apply:
        return "eligible"
    index = await build_index(graph, summary, turns, docs)
    if not index:
        return "empty"
    rows, _, _ = await graph.driver.execute_query(
        _UPDATE, **params, summary=summary, turns=turns, docs=docs, **index
    )
    return "updated" if rows else "skipped"


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    entries = json.load(sys.stdin)
    settings = get_settings()
    graph = create_graphiti(settings, create_genai_client(settings))
    sem = asyncio.Semaphore(3)

    async def run(entry):
        async with sem:
            try:
                return await backfill(graph, args.user, entry, args.apply)
            except Exception as exc:
                return "error_" + type(exc).__name__

    try:
        counts = Counter(await asyncio.gather(*(run(entry) for entry in entries)))
        print(dict(counts))
        if any(key.startswith("error_") for key in counts):
            sys.exit(1)
    finally:
        await graph.close()


if __name__ == "__main__":
    asyncio.run(main())
