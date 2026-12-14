"""Index selected eligible episodes without re-ingesting them. Default is a read-only preview.

python -m app.scripts.index_continuity --user USER --episode UUID [--episode UUID ...] [--apply]
"""

import argparse
import asyncio
from uuid import UUID

from app.core.config import create_genai_client, get_settings
from app.core.graphiti_client import create_graphiti
from app.services.continuity import CANDIDATES, index_episode


async def run(graph, user, ids, *, apply=False):
    records, _, _ = await graph.driver.execute_query(CANDIDATES, user=user, ids=ids, routing_="r")
    print(f"Eligible {len(records)} of {len(set(ids))}. Apply = {apply}")
    for record in records:
        result = await index_episode(
            graph,
            user,
            record["id"],
            record["summary"],
            record["turns"],
            apply=apply,
            documents=record.get("documents") or [],
        )
        # Keep private passages out of shell history and logs.
        print(record["id"][:8], result["kinds"] if result else "skipped")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True)
    parser.add_argument("--episode", type=UUID, action="append", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if len(args.episode) > 100:
        parser.error("Select at most 100 episodes per run.")
    settings = get_settings()
    graph = create_graphiti(settings, create_genai_client(settings))

    async def execute():
        try:
            await run(graph, args.user, [str(uid) for uid in args.episode], apply=args.apply)
        finally:
            await graph.close()

    asyncio.run(execute())


if __name__ == "__main__":
    main()
